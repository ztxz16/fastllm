//
// Created by huangyuyang on 6/25/23.
//

#include "basellm.h"
#include "parallel/model.h"
#include "models/mimo_tool_grammar.h"
#include "utils.h"
#include "utils/checkpoint_trace.h"
#include "utils/cuda_cache_budget.h"
#include "utils/load_stage_timing.h"
#include "utils/prefix_cache_logging.h"
#include "utils/inference_trace.h"
#include "utils/dense_id_set.h"
#include "utils/paged_prefix_preview.h"
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <climits>
#include <algorithm>
#include <chrono>
#include <exception>
#include <set>
#include <tuple>
#include <unordered_set>

#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/cuda/cudaworkspace.h"
#endif

namespace fastllm {
    namespace {
        // A-3: monotonic request-lease generation. Deliberately separate from
        // page timestamps, recycle serials and copy generations.
        std::atomic<uint64_t> gPagedPageOwnerGeneration{0};

        // RECORDOPT (FASTLLM_QWEN35_RECORD_FAST=1, default off). Strict opt-in:
        // any value other than "1" keeps the per-manager inline hash path.
        bool RecordOptFastEnabled() {
            static const bool enabled = [] {
                const char *value = std::getenv("FASTLLM_QWEN35_RECORD_FAST");
                return value != nullptr && std::strcmp(value, "1") == 0;
            }();
            return enabled;
        }

        // One checkpoint records the same text range into every (layer, K/V,
        // rank) manager. Those managers share the token range and page length,
        // so the page hashes are computed once and reused. Entries are keyed by
        // (pageLen, prefix-callback set); a new key recomputes, never reuses.
        struct SharedPageHashes {
            PagedCacheManager::PageHashes hashes[2];
            int pageLen[2] = {-1, -1};
            bool withPrefix[2] = {false, false};
            bool ready[2] = {false, false};
            int next = 0;
            const PagedCacheManager::PageHashes *Get(const std::vector<int> &tokens,
                                                     int len, bool prefix) {
                for (int slot = 0; slot < 2; slot++) {
                    if (ready[slot] && pageLen[slot] == len && withPrefix[slot] == prefix) {
                        return &hashes[slot];
                    }
                }
                const int slot = next;
                next = slot == 0 ? 1 : 0;
                PagedCacheManager::PreparePageHashes(hashes[slot], tokens.data(),
                                                    tokens.size(), len, nullptr, prefix);
                ready[slot] = true;
                pageLen[slot] = len;
                withPrefix[slot] = prefix;
                return &hashes[slot];
            }
        };
    }
    void RecordRequestNativeCommit(ResponseContext *context, bool prompt) {
        if (context == nullptr || GetFastllmObservabilityMode() == FastllmObservabilityMode::Off) return;
        auto &m = context->nativeGeneration;
        const bool first = m.generatedTokens == 0;
        const uint64_t firstNs = first ? FastllmObservationTimestampNs() : 0;
        m.Commit(prompt, firstNs);
        RecordRequestDecodeProgress(context, 1); // committed queue entries only
    }

    void RecordRequestNativeStep(ResponseContext *context, bool prompt, bool partial,
                                 int tokens, uint64_t beginNs, uint64_t endNs,
                                 uint64_t visionNs) {
        if (context == nullptr || GetFastllmObservabilityMode() == FastllmObservabilityMode::Off) return;
        auto &m = context->nativeGeneration;
        RecordRequestDiagnosticProgress(context->requestId, endNs);
        if (prompt) {
            m.Prefill(std::max(0, tokens), beginNs, endNs, visionNs);
            BeginRequestPrefillStatus(context->requestId,
                std::max(0, context->inputTokens - context->cacheLen));
            const uint64_t observedBegin = endNs > beginNs && visionNs < endNs - beginNs
                ? beginNs + visionNs : endNs;
            RecordRequestPrefillStatus(context->requestId, m.prefillTokens, observedBegin, endNs);
            if (!partial) {
                m.Ready(FastllmObservationTimestampNs());
                if (!m.prefillReported) {
                    const int input = std::max(0, context->inputTokens);
                    const int cached = std::min(input, std::max(0, context->cacheLen));
                    FastllmEvent("prefill", context->requestId, "prefill_summary",
                                 "measurement=native_forward_excluding_vision input_tokens=%d cached_input_tokens=%d "
                                 "missed_input_tokens=%d prefill_tokens=%llu elapsed_ns=%llu excluded_vision_ns=%llu",
                                 input, cached, input - cached, (unsigned long long)m.prefillTokens,
                                 (unsigned long long)m.prefillElapsedNs, (unsigned long long)m.excludedVisionNs);
                    if (m.prefillClockValid && m.prefillTokens > 0 && m.prefillElapsedNs > 0) {
                        FastllmEvent("prefill", context->requestId, "prefill_speed",
                                     "measurement=native_forward_excluding_vision prefill_tokens=%llu elapsed_ns=%llu "
                                     "elapsed_ms=%.3f prefill_tokens_s=%.3f",
                                     (unsigned long long)m.prefillTokens, (unsigned long long)m.prefillElapsedNs,
                                     double(m.prefillElapsedNs) / 1e6,
                                     double(m.prefillTokens) * 1e9 / double(m.prefillElapsedNs));
                    }
                    m.prefillReported = true;
                    RecordRequestDecodeStatus(context->requestId, m.generatedTokens, 0,
                                              m.generationStartNs, m.generationStartNs, false);
                }
            }
        } else {
            m.DecodeEnd(endNs);
            RecordRequestDecodeStatus(context->requestId, m.generatedTokens, m.decodeTokens,
                                      m.generationStartNs, endNs, context->isEnding);
            if (m.HasDecodeRate() && (context->isEnding || endNs - m.lastReportNs >= 1000000000ULL)) {
                FastllmEvent("decode", context->requestId, "native_decode",
                             "measurement=committed_tokens_after_prefill timing_scope=post_prefill_native_generation "
                             "generated_tokens=%llu prefill_generated_tokens=%llu native_decode_tokens=%llu "
                             "window_start_ns=%llu window_end_ns=%llu elapsed_ns=%llu elapsed_ms=%.3f native_tokens_s=%.3f",
                             (unsigned long long)m.generatedTokens, (unsigned long long)m.prefillGeneratedTokens,
                             (unsigned long long)m.decodeTokens, (unsigned long long)m.generationStartNs,
                             (unsigned long long)m.generationEndNs,
                             (unsigned long long)(m.generationEndNs - m.generationStartNs),
                             double(m.generationEndNs - m.generationStartNs) / 1e6, m.DecodeTokensPerSecond());
                m.lastReportNs = endNs;
            }
        }
        if (!m.firstTokenReported && m.createdNs > 0 && m.firstCommitNs >= m.createdNs && m.firstCommitNs > 0) {
            FastllmEvent("output", context->requestId, "native_first_token",
                         "measurement=native_committed_token window_start_ns=%llu window_end_ns=%llu ttft_ms=%.3f",
                         (unsigned long long)m.createdNs, (unsigned long long)m.firstCommitNs,
                         double(m.firstCommitNs - m.createdNs) / 1e6);
            m.firstTokenReported = true;
        }
        if (context->isEnding && !m.finishedReported) {
            if (FastllmObservabilityDebugEnabled()) {
                FastllmEvent("output", context->requestId, "native_generation_summary",
                             "generated_tokens=%llu prefill_generated_tokens=%llu native_decode_tokens=%llu "
                             "counter_source=committed_output_queue native_rate_available=%d native_average_tokens_s=%.3f "
                             "dflash_steps=%llu dflash_accepted_total=%llu dflash_accept_mean=%.3f",
                             (unsigned long long)m.generatedTokens, (unsigned long long)m.prefillGeneratedTokens,
                             (unsigned long long)m.decodeTokens, m.HasDecodeRate() ? 1 : 0, m.DecodeTokensPerSecond(),
                             (unsigned long long)m.dflashSteps, (unsigned long long)m.dflashAcceptedTotal,
                             m.DFlashAcceptMean());
            } else {
                FastllmEvent("output", context->requestId, "native_generation_summary",
                             "generated_tokens=%llu prefill_generated_tokens=%llu native_decode_tokens=%llu "
                             "counter_source=committed_output_queue native_rate_available=%d native_average_tokens_s=%.3f",
                             (unsigned long long)m.generatedTokens, (unsigned long long)m.prefillGeneratedTokens,
                             (unsigned long long)m.decodeTokens, m.HasDecodeRate() ? 1 : 0, m.DecodeTokensPerSecond());
            }
            m.finishedReported = true;
        }
    }

    void RecordRequestPrefillProgress(ResponseContext *context, int tokens) {
        if (context != nullptr && tokens > 0) {
            context->progressPrefillTokens += tokens;
        }
    }

    void RecordRequestDecodeProgress(ResponseContext *context, int tokens) {
        if (context != nullptr && tokens > 0) {
            context->progressDecodeTokens += tokens;
        }
    }

    void ReportRequestProgress(ResponseContext *context, const char *phase,
                               bool force) {
        if (context == nullptr) return;
        const auto now = std::chrono::steady_clock::now();
        if (context->progressLastReport == std::chrono::steady_clock::time_point()) {
            context->progressLastReport = now;
        }
        const double elapsed = std::chrono::duration<double>(
            now - context->progressLastReport).count();
        if (!force && elapsed < 1.0) return;
        const double safeElapsed = std::max(elapsed, 1e-9);
        const char *effectivePhase = phase != nullptr ? phase : "unknown";
        if (context->progressPrefillTokens > 0 && context->progressDecodeTokens > 0) {
            effectivePhase = "mixed";
        } else if (context->progressDecodeTokens > 0) {
            effectivePhase = "decode";
        } else if (context->progressPrefillTokens > 0) {
            effectivePhase = "prefill";
        }
        int effectiveReused = 0;
        for (const auto &segment : context->cacheSegments)
            effectiveReused += std::max(0, segment.effectiveReusedTokens);
        if (GetFastllmObservabilityMode() != FastllmObservabilityMode::Off) {
            FastllmEvent(
                "progress", context->requestId, "progress",
                "phase=%s elapsed_s=%.3f prefill_interval_tokens_s=%.2f committed_interval_tokens_s=%.2f "
                "l1_reused_tokens=%d l2_reused_tokens=%d l3_reused_tokens=%d "
                "effective_reused_tokens=%d prefix_lookup_ms=%.1f prefix_restore_ms=%.1f "
                "ssd_read_mib_s=%.2f ssd_restore_tokens_s=%.2f vision_ssd_load_mib_s=%.2f",
                effectivePhase, safeElapsed,
                context->progressPrefillTokens / safeElapsed,
                context->progressDecodeTokens / safeElapsed,
                context->progressL1Tokens, context->progressL2Tokens,
                context->progressL3Tokens, effectiveReused,
                context->progressPrefixLookupMs,
                context->progressPrefixRestoreMs, context->progressSsdReadMiBS,
                context->progressSsdRestoreTokensS,
                context->progressVisionSsdMiBS);
        } else {
            FastllmEvent(
                "progress", context->requestId, "progress",
                "phase=%s elapsed_s=%.3f prefill_tokens_s=%.2f output_tokens_s=%.2f "
                "effective_reused_tokens=%d",
                effectivePhase, safeElapsed,
                context->progressPrefillTokens / safeElapsed,
                context->progressDecodeTokens / safeElapsed, effectiveReused);
        }
        context->progressPrefillTokens = 0;
        context->progressDecodeTokens = 0;
        context->progressLastReport = now;
    }

    namespace {
        // Only the single-request forward splits a long text input into chunks.
        // A restored prefix already owns a request slot and can enter the decode
        // pass with many prompt tokens still to consume.
        static bool CanBatchUnchunkedInput(const std::vector<int> &selectedLens,
                                           size_t inputLength, int chunkSize) {
            return chunkSize <= 0 || selectedLens.empty() ||
                (selectedLens.front() <= chunkSize && inputLength <= (size_t)chunkSize);
        }
        static void SplitPrefillInput(const Data &input, int start, int count, Data &output) {
            // Keep host token/position metadata on the host while chunking.
            // Dispatching Split to GPU0 makes TP workers clone and peer-copy
            // each chunk, introducing cross-device synchronization before use.
            if (input.dataDevice == DataDevice::CPU && input.dataType == FLOAT32 &&
                input.dims.size() == 2 && input.dims[0] == 1 && input.cpuData &&
                input.strides.size() == 2 && input.strides[1] == 1) {
                Data view(FLOAT32, {1, count}, DataDevice::CPU,
                          input.cpuData + (size_t)start * sizeof(float));
                output.CopyFrom(view);
            } else {
                Split(input, 1, start, start + count, output);
            }
        }

        static void SetSamplingHistory(LastTokensManager &manager, size_t row,
                                       const GenerationConfig &config, const LastTokensUnit &history) {
            if (manager.units.size() <= row) manager.units.resize(row + 1);
            if (config.NeedsTokenHistory()) {
                manager.units[row] = history;
            } else {
                // Preserve row alignment and last_n for fallback samplers,
                // without copying unused tree nodes or replacing the queue.
                manager.units[row].Init(config.last_n);
            }
        }

        static std::vector<float>* CreatePendingResultLogits(const GenerationConfig &config) {
            return config.output_logits ? new std::vector<float>() : nullptr;
        }

        static void QueueGeneratedResultLogits(ResponseContext *ctx,
                                               std::vector<std::vector<float>*> &logits,
                                               int index) {
            if (ctx == nullptr || index < 0 || index >= (int)logits.size() || logits[index] == nullptr) {
                return;
            }
            ctx->resultLogits.push(logits[index]);
            logits[index] = nullptr;
        }

        static void ReleasePendingResultLogits(std::vector<std::vector<float>*> &logits) {
            for (auto *&item : logits) {
                delete item;
                item = nullptr;
            }
        }

        static void ReleasePagedCachePages(Data &cache, bool clearDims = false) {
            auto *detail = inference_trace::CurrentDetail();
            inference_trace::DetailSpan releaseTrace("release.descriptors", detail);
            // A TP root can mirror a local shard, and views may partially
            // overlap. Deduplicate by physical pool/page, preserving first-use
            // release order without allocating a tree node for every page.
            struct PageMarks {
                std::vector<uint64_t> words;
                std::vector<size_t> touched;
                std::vector<int> pages;
                void Begin(int count) {
                    for (size_t word : touched) words[word] = 0;
                    touched.clear(); pages.clear();
                    if (words.size() < ((size_t)count + 63) / 64) words.resize(((size_t)count + 63) / 64);
                }
                void Add(int page) {
                    const size_t word = (size_t)page / 64;
                    const uint64_t bit = uint64_t(1) << (page % 64);
                    if (words[word] & bit) return;
                    if (!words[word]) touched.push_back(word);
                    words[word] |= bit;
                    pages.push_back(page);
                }
            };
            static thread_local PageMarks marks;
            std::vector<Data *> descriptors;
            descriptors.reserve(1 + cache.multiDeviceDatas.size());
            descriptors.push_back(&cache);
            if (cache.multiDeviceData)
                for (auto &entry : cache.multiDeviceDatas)
                    if (entry.second) descriptors.push_back(entry.second);
            std::vector<PagedCacheManager *> pools;
            pools.reserve(descriptors.size());
            for (auto *view : descriptors) {
                if (!ReleaseKvMemCache(*view) && view->isPagedKVCache &&
                    view->pagedKVCacheData && !view->pageIndex.empty() &&
                    std::find(pools.begin(), pools.end(), view->pagedKVCacheData) == pools.end())
                    pools.push_back(view->pagedKVCacheData);
            }
            if (detail) {
                detail->Count("release.descriptor_count", descriptors.size());
                detail->Count("release.pool_count", pools.size());
            }
            for (auto *pool : pools) {
                releaseTrace.Next("release.deduplicate");
                marks.Begin(pool->maxPages);
                for (auto *view : descriptors) {
                    if (!view->isPagedKVCache || view->pagedKVCacheData != pool) continue;
                    for (int page : view->pageIndex) marks.Add(page);
                }
                if (detail) detail->Count("release.page_count", marks.pages.size());
                releaseTrace.Next("release.manager");
                pool->ReleasePageIndices(marks.pages);
                releaseTrace.Next("release.clear_views");
                for (auto *view : descriptors)
                    if (view->isPagedKVCache && view->pagedKVCacheData == pool) {
                        view->pageIndex.clear(); view->lastPageLen = 0;
                    }
            }
            if (clearDims) for (auto *view : descriptors) view->dims.clear();
        }

        static bool ToolCallConstraintStartsWith(const std::string &text, const std::string &prefix) {
            return text.size() >= prefix.size() &&
                   memcmp(text.data(), prefix.data(), prefix.size()) == 0;
        }

        static bool ContainsToolCallPrefix(
                const std::vector<std::string> &prefixes,
                const std::string &target) {
            return std::find(prefixes.begin(), prefixes.end(), target) !=
                   prefixes.end();
        }

        static void KeepLaterPosition(std::string::size_type candidate,
                                      std::string::size_type &position) {
            if (position == std::string::npos ||
                (candidate != std::string::npos && candidate > position)) {
                position = candidate;
            }
        }

        static bool FindLastPrefix(const std::string &text,
                                   const std::vector<std::string> &prefixes,
                                   std::string::size_type &bestPos,
                                   const std::string **bestPrefix) {
            bestPos = std::string::npos;
            *bestPrefix = nullptr;
            for (const auto &prefix : prefixes) {
                if (prefix.empty()) {
                    continue;
                }
                auto pos = text.rfind(prefix);
                if (pos == std::string::npos) {
                    continue;
                }
                if (bestPos == std::string::npos || pos > bestPos) {
                    bestPos = pos;
                    *bestPrefix = &prefix;
                }
            }
            return *bestPrefix != nullptr;
        }

        static bool FindLastPrefixBefore(const std::string &text,
                                         const std::vector<std::string> &prefixes,
                                         std::string::size_type exclusiveEnd,
                                         std::string::size_type &bestPos) {
            bestPos = std::string::npos;
            if (exclusiveEnd == std::string::npos || exclusiveEnd > text.size()) {
                exclusiveEnd = text.size();
            }
            for (const auto &prefix : prefixes) {
                if (prefix.empty() || exclusiveEnd < prefix.size()) {
                    continue;
                }
                auto pos = text.rfind(prefix, exclusiveEnd - prefix.size());
                if (pos == std::string::npos) {
                    continue;
                }
                if (bestPos == std::string::npos || pos > bestPos) {
                    bestPos = pos;
                }
            }
            return bestPos != std::string::npos;
        }

        static std::string::size_type FindLastNeedleBefore(
                const std::string &text,
                const std::vector<std::string> &needles,
                std::string::size_type exclusiveEnd) {
            std::string::size_type bestPos = std::string::npos;
            if (exclusiveEnd == std::string::npos || exclusiveEnd > text.size()) {
                exclusiveEnd = text.size();
            }
            for (const auto &needle : needles) {
                if (needle.empty() || exclusiveEnd < needle.size()) {
                    continue;
                }
                auto pos = text.rfind(needle, exclusiveEnd - needle.size());
                if (pos == std::string::npos) {
                    continue;
                }
                if (bestPos == std::string::npos || pos > bestPos) {
                    bestPos = pos;
                }
            }
            return bestPos;
        }

        static bool HasUnclosedToolCallParameterBefore(
                const std::string &text,
                const GenerationConfig &config,
                std::string::size_type invokePos,
                std::string::size_type parameterPos) {
            std::string::size_type previousParameterPos = std::string::npos;
            if (!FindLastPrefixBefore(text, config.tool_call_parameter_name_prefixes,
                                      parameterPos, previousParameterPos) ||
                previousParameterPos < invokePos) {
                return false;
            }

            static const std::vector<std::string> dsmlParameterCloseTags = {
                    "</｜DSML｜parameter>",
                    "</｜DSML｜ parameter>",
                    "</\\DSML\\ parameter>",
                    "</\\DSML\\parameter>",
            };
            auto closePos = FindLastNeedleBefore(
                text, dsmlParameterCloseTags, parameterPos);
            if (ContainsToolCallPrefix(
                    config.tool_call_parameter_name_prefixes,
                    "<parameter name=\"")) {
                static const std::vector<std::string> dotsParameterCloseTags = {
                    "</parameter>",
                };
                KeepLaterPosition(
                    FindLastNeedleBefore(
                        text, dotsParameterCloseTags, parameterPos),
                    closePos);
            }
            if (closePos != std::string::npos && closePos > previousParameterPos) {
                return false;
            }
            return true;
        }

        static bool FindActiveToolCallNamePartial(const std::string &text,
                                                  const GenerationConfig &config,
                                                  std::string &partial) {
            if (!config.tool_call_name_constraint_enabled ||
                config.tool_call_allowed_names.empty() ||
                config.tool_call_invoke_name_prefixes.empty()) {
                return false;
            }
            const std::string terminator =
                    config.tool_call_name_terminator.empty() ? "\"" : config.tool_call_name_terminator;
            std::string::size_type bestPos = std::string::npos;
            const std::string *bestPrefix = nullptr;
            if (!FindLastPrefix(text, config.tool_call_invoke_name_prefixes,
                                bestPos, &bestPrefix)) {
                return false;
            }
            auto nameStart = bestPos + bestPrefix->size();
            if (text.find(terminator, nameStart) != std::string::npos) {
                return false;
            }
            partial = text.substr(nameStart);
            return true;
        }

        static bool FindActiveToolCallInvokeName(const std::string &text,
                                                 const GenerationConfig &config,
                                                 std::string &toolName,
                                                 std::string::size_type &invokePos) {
            if (config.tool_call_invoke_name_prefixes.empty()) {
                return false;
            }
            const std::string terminator =
                    config.tool_call_name_terminator.empty() ? "\"" : config.tool_call_name_terminator;
            std::string::size_type bestPos = std::string::npos;
            const std::string *bestPrefix = nullptr;
            if (!FindLastPrefix(text, config.tool_call_invoke_name_prefixes,
                                bestPos, &bestPrefix)) {
                return false;
            }
            auto nameStart = bestPos + bestPrefix->size();
            auto terminatorPos = text.find(terminator, nameStart);
            if (terminatorPos == std::string::npos) {
                return false;
            }
            static const std::vector<std::string> dsmlInvokeCloseTags = {
                "</｜DSML｜invoke>",
                "</｜DSML｜ invoke>",
                "</\\DSML\\ invoke>",
                "</\\DSML\\invoke>",
            };
            auto closePos = FindLastNeedleBefore(
                text, dsmlInvokeCloseTags, text.size());
            if (ContainsToolCallPrefix(
                    config.tool_call_invoke_name_prefixes,
                    "<invoke name=\"")) {
                static const std::vector<std::string> dotsInvokeCloseTags = {
                    "</invoke>",
                };
                KeepLaterPosition(
                    FindLastNeedleBefore(
                        text, dotsInvokeCloseTags, text.size()),
                    closePos);
            }
            if (closePos != std::string::npos && closePos > bestPos) {
                return false;
            }
            toolName = text.substr(nameStart, terminatorPos - nameStart);
            invokePos = bestPos;
            return !toolName.empty();
        }

        static bool FindActiveToolCallParameterNamePartial(
                const std::string &text,
                const GenerationConfig &config,
                std::string &partial,
                std::vector<std::string> &allowedNames) {
            if (!config.tool_call_parameter_name_constraint_enabled ||
                config.tool_call_allowed_parameter_names.empty() ||
                config.tool_call_parameter_name_prefixes.empty()) {
                return false;
            }
            std::string toolName;
            std::string::size_type invokePos = std::string::npos;
            if (!FindActiveToolCallInvokeName(text, config, toolName, invokePos)) {
                return false;
            }
            auto allowedIt = config.tool_call_allowed_parameter_names.find(toolName);
            if (allowedIt == config.tool_call_allowed_parameter_names.end() ||
                allowedIt->second.empty()) {
                return false;
            }
            std::string::size_type parameterPos = std::string::npos;
            const std::string *parameterPrefix = nullptr;
            if (!FindLastPrefix(text, config.tool_call_parameter_name_prefixes,
                                parameterPos, &parameterPrefix)) {
                return false;
            }
            if (parameterPos == std::string::npos || parameterPos < invokePos) {
                return false;
            }
            if (HasUnclosedToolCallParameterBefore(text, config,
                                                   invokePos, parameterPos)) {
                return false;
            }
            const std::string terminator =
                    config.tool_call_name_terminator.empty() ? "\"" : config.tool_call_name_terminator;
            auto nameStart = parameterPos + parameterPrefix->size();
            if (text.find(terminator, nameStart) != std::string::npos) {
                return false;
            }
            partial = text.substr(nameStart);
            allowedNames = allowedIt->second;
            return true;
        }

        static bool IsToolCallEnumTokenAllowed(const std::string &partial,
                                               const std::string &tokenText,
                                               const std::vector<std::string> &allowedValues,
                                               const std::string &terminator) {
            if (tokenText.empty()) {
                return false;
            }
            std::string combined = partial + tokenText;
            auto terminatorPos = combined.find(terminator);
            std::string namePart = terminatorPos == std::string::npos ?
                                   combined : combined.substr(0, terminatorPos);
            for (const auto &name : allowedValues) {
                if (terminatorPos != std::string::npos) {
                    if (namePart == name) {
                        return true;
                    }
                    continue;
                }
                if (ToolCallConstraintStartsWith(name, namePart)) {
                    return true;
                }
            }
            return false;
        }

        static bool IsPureGpuDeviceSpec(const std::string &device) {
#ifndef USE_CUDA
            return false;
#else
            std::map<int, int> ratios;
            std::vector<int> devices;
            if (device == "cuda") {
                return true;
            }
            if (device == "multicuda") {
                return true;
            }
            if (device.rfind("cuda:", 0) == 0) {
                devices = ParseDeviceIds(device, "cuda", ratios);
            } else if (device.rfind("multicuda:", 0) == 0) {
                devices = ParseDeviceIds(device, "multicuda", ratios);
            } else {
                return false;
            }
            if (devices.empty()) {
                return false;
            }
            for (int id : devices) {
                if (id == 99999) {
                    return false;
                }
            }
            return true;
#endif
        }

        static bool IsPureGpuDeviceMap(const std::map<std::string, int> &deviceMap) {
            bool hasGpuDevice = false;
            for (auto &it : deviceMap) {
                if (it.second <= 0) {
                    continue;
                }
                if (!IsPureGpuDeviceSpec(it.first)) {
                    return false;
                }
                hasGpuDevice = true;
            }
            return hasGpuDevice;
        }

        static bool IsPureGpuMode(const basellm *model) {
            if (model == nullptr || !IsPureGpuDeviceMap(model->deviceMap)) {
                return false;
            }
            return (model->moeDeviceMap.empty() || IsPureGpuDeviceMap(model->moeDeviceMap)) &&
                   (model->moeDeviceLayers < 0 || model->layeredMoeDeviceMap.empty() ||
                    IsPureGpuDeviceMap(model->layeredMoeDeviceMap));
        }

        static void PrintLoopProfile(const char *loopName,
                                     const std::vector<int> &seqLens,
                                     int outputTokens,
                                     const std::chrono::system_clock::time_point &startTime) {
            PrintProfiler();
            int total = 0;
            for (int len : seqLens) {
                total += len;
            }
            float spend = GetSpan(startTime, std::chrono::system_clock::now());
            float tokenPerSecond = spend > 0.0f ? (float)total / spend : 0.0f;
            printf("[fastllm-profile] loop = %s, batch = %d, input tokens = %d, output tokens = %d, spend = %f s, tokens / s = %f\n",
                   loopName, (int)seqLens.size(), total, outputTokens, spend, tokenPerSecond);
        }
    }

    static int NormalizeMaxBatchByModelCapability(basellm *model, int maxBatch) {
        if (model != nullptr && !model->canDoBatchForward && !model->canDoConcurrentForward) {
            model->maxBatch = 1;
            return 1;
        }
        return maxBatch;
    }

    bool basellm::CanUseGPUForward() const {
        return IsPureGpuMode(this);
    }

    int ResponseContextDict::CreateHandle() {
        std::lock_guard<std::mutex> lock(locker);
        // Cancelled async fetches may outlive removal. Do not immediately
        // recycle their handle for the next request (the ABA problem).
        // 0 means "no request" across the codebase (CommitIdentity::Valid()
        // requires a non-zero requestId; qwen3_5.cpp treats <=0 as unset),
        // so handles start at 1 and wrap back to 1.
        int newId;
        do {
            if (nextHandle <= 0) nextHandle = 1;
            newId = nextHandle;
            nextHandle = nextHandle == INT_MAX ? 1 : nextHandle + 1;
        } while (dicts.find(newId) != dicts.end());
        dicts[newId] = new ResponseContext();
        dicts[newId]->requestId = (uint64_t)newId;
        // A-3: stable per-request owner lease. ResponseContext is raw new/delete
        // and cannot outlive itself, so background saves hold this lease.
        dicts[newId]->pagedPageOwnerLease = std::make_shared<PagedPageOwnerLease>();
        dicts[newId]->pagedPageOwnerLease->requestId = (uint64_t)newId;
        dicts[newId]->pagedPageOwnerLease->generation =
            gPagedPageOwnerGeneration.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (GetFastllmObservabilityMode() != FastllmObservabilityMode::Off) {
            BeginFastllmNativeRequest((uint64_t)newId);
            dicts[newId]->nativeGeneration.createdNs = FastllmObservationTimestampNs();
        }
        dicts[newId]->progressLastReport = std::chrono::steady_clock::now();
        dicts[newId]->generation = ++nextGeneration;
        return newId;
    }

    ResponseContext *ResponseContextDict::GetHandle(int handleId) {
        locker.lock();
        ResponseContext *ret = dicts.find(handleId) != dicts.end() ? dicts[handleId] : nullptr;
        locker.unlock();
        return ret;
    }

    void ResponseContextDict::RemoveHandle(int handleId) {
        locker.lock();
        if (dicts.find(handleId) != dicts.end()) {
            if (GetFastllmObservabilityMode() != FastllmObservabilityMode::Off)
                FastllmEvent("lifecycle", handleId, "native_context_cleanup_begin",
                             "ending=%d abort_requested=%d", dicts[handleId]->isEnding, int(dicts[handleId]->isAbort.load(std::memory_order_acquire)));
            delete dicts[handleId];
            dicts.erase(handleId);
            if (GetFastllmObservabilityMode() != FastllmObservabilityMode::Off)
                EndFastllmNativeRequest(handleId);
        }
        locker.unlock();
    }

    ResponseContext::~ResponseContext() {
        // A tensor-parallel cache descriptor mirrors the first local shard's
        // page metadata without owning an additional page reference.  Release
        // the root and all local descriptors as one deduplicated unit before
        // their Data destructors run, otherwise rank 0 pages are released
        // twice and can invalidate a retained prefix snapshot.
        for (auto &kv : pastKeyValues) {
            ReleasePagedCachePages(kv.first);
            ReleasePagedCachePages(kv.second);
        }

        for (auto &item : multimodalInput) {
            for (auto *data : item.second) {
                delete data;
            }
        }
        multimodalInput.clear();

        while (!resultLogits.empty()) {
            delete resultLogits.front();
            resultLogits.pop();
        }
    }

    void ResponseContext::Init(int blocks, DataType, DataType kvCacheDataType) {
        pdPrefillGroup = -1;
        pastKeyValues.clear();
        // A request owns two cache descriptors per transformer block.  Without
        // reserving here, vector growth repeatedly copy-constructs every Data
        // descriptor already inserted.  Qwen3.5 has enough blocks for that
        // O(blocks^2) setup work to serialize a burst of HTTP requests and
        // split one batch into multiple prefills before any GPU work starts.
        pastKeyValues.reserve(blocks);
        for (int i = 0; i < blocks; i++) {
            pastKeyValues.emplace_back(
                std::piecewise_construct,
                std::forward_as_tuple(kvCacheDataType),
                std::forward_as_tuple(kvCacheDataType));
            pastKeyValues.back().first.SetKVCache();
            pastKeyValues.back().second.SetKVCache();
        }
        intParams.clear();
        toolCallConstraintGeneratedText.clear();
        currentTokens.clear();
        allTokens.clear();
        prefixImages.clear();
        while (resultTokenQueue.size() > 0){
            resultTokenQueue.pop();
        }
        isEnding = replayingKV = false;
        originalCachedInputTokens = -1;
        preTokens = 0;
    }

    void ResponseContext::SetImagePrefixKeys(int imageTokenId) {
        prefixImages.clear();
        auto keys = multimodalInput.find("image_cache_keys");
        auto frames = multimodalInput.find("image_frames");
        if (keys != multimodalInput.end() && keys->second.size() == 1 &&
            frames != multimodalInput.end() && !frames->second.empty() &&
            !multimodalInput.count("video_frames")) {
            const Data *digest = keys->second[0];
            if (digest && digest->cpuData && digest->dataType == DataType::INT32 &&
                digest->dims == std::vector<int>({(int)frames->second.size(), 8})) {
                std::vector<ResponseContext::PrefixImage> images;
                for (int i = 0; i < (int)allTokens.size(); ++i) {
                    if (allTokens[i] != imageTokenId || (i && allTokens[i - 1] == imageTokenId)) continue;
                    if (images.size() == frames->second.size()) { images.clear(); break; }
                    ResponseContext::PrefixImage image;
                    image.first = i;
                    memcpy(image.second.data(), digest->cpuData + 32 * images.size(), 32);
                    images.push_back(image);
                }
                if (images.size() == frames->second.size()) prefixImages = std::move(images);
            }
        }
    }

    void ResponseContext::TryRecord(basellm *model) {
        // PD decode bypasses host history restoration. Do not build unused CPU
        // snapshots; models with resident GPU history retain their native cache.
        if (model->IsPDDecode() && !model->HasPDResidentPrefixCache()) return;
        if (model->kvMemConfig.enabled && !model->SupportsKvMemPrefixCache()) return;
        if (model->DeferHistoryCacheRestore()) this->TryRecordPagedCache(model);
        else model->TryRecordResponseContext(this);
    }

    void basellm::TryRecordResponseContext(ResponseContext *context) {
        // These caches are keyed only by token IDs. Media placeholders do not
        // identify their pixels, embeddings, or multimodal position state.
        if (context == nullptr || !context->multimodalInput.empty()) {
            return;
        }
        this->TryRecordHistoryCache(context->allTokens);
        if (this->saveHistoryChat && this->UseGenericHistoryCache()) {
            this->pastKVCacheManager.Record(context->allTokens, context->allTokens.size(), &context->pastKeyValues);
        }
    }

    struct basellm::ToolCallConstraintCache {
        using Key = std::tuple<std::string, std::string, std::vector<std::string>>;
        uint64_t vocabularyRevision = 0;
        bool byteAsChar = false;
        std::string preTokenizer;
        std::vector<std::pair<int, std::string>> decodedTokens;
        std::map<Key, std::vector<int>> states;
        size_t stateBytes = 0;
    };

    void basellm::PrepareToolCallConstraint(ResponseContext *context, GenerationConfig &generationConfig) {
        if (context) generationConfig.tool_call_grammar_state = context->generationConfig.tool_call_grammar_state;
        generationConfig.tool_call_generated_text = context ? context->toolCallConstraintGeneratedText : "";
        PrepareToolCallConstraint(generationConfig);
    }

    void basellm::PrepareToolCallConstraint(GenerationConfig &generationConfig) {
        generationConfig.tool_call_allowed_token_ids.clear();
        if (generationConfig.tool_call_grammar) {
            std::call_once(toolConstraintVocabularyOnce, [&] {
                AssertInFastLLM(!weight.tokenizer.tokenToStringDict.empty(),
                    "MiMo tool grammar requires a native tokenizer vocabulary.");
                auto tokens = std::make_shared<std::vector<std::string>>();
                for (const auto &entry : weight.tokenizer.tokenToStringDict) {
                    if (entry.first < 0) continue;
                    if ((int)tokens->size() <= entry.first) tokens->resize(entry.first + 1);
                    (*tokens)[entry.first] = weight.tokenizer.DecodeTokens({entry.first});
                }
                // The output head can be padded beyond the tokenizer vocabulary.
                // Empty entries stay forbidden, but the bitset must cover all logits.
                auto head = weight.weight.find("lm_head.weight");
                if (head != weight.weight.end() && !head->second.dims.empty())
                    tokens->resize(std::max(tokens->size(), (size_t)head->second.dims[0]));
                toolConstraintVocabulary = std::make_shared<MimoToolVocabulary>(std::move(tokens));
            });
            std::set<int> stops(eos_token_ids.begin(), eos_token_ids.end());
            stops.insert(eos_token_id);
            stops.insert(generationConfig.stop_token_ids.begin(), generationConfig.stop_token_ids.end());
            generationConfig.tool_call_grammar->Bind(toolConstraintVocabulary, stops);
            generationConfig.tool_call_token_mask = generationConfig.tool_call_grammar->Mask(
                generationConfig.tool_call_grammar_state);
            return;
        }
        if (!generationConfig.tool_call_name_constraint_enabled &&
            !generationConfig.tool_call_parameter_name_constraint_enabled) {
            return;
        }
        std::string partial;
        std::vector<std::string> allowedValues;
        if (!FindActiveToolCallParameterNamePartial(
                    generationConfig.tool_call_generated_text,
                    generationConfig,
                    partial,
                    allowedValues)) {
            if (!FindActiveToolCallNamePartial(
                        generationConfig.tool_call_generated_text,
                        generationConfig,
                        partial)) {
                return;
            }
            allowedValues = generationConfig.tool_call_allowed_names;
        }
        if (allowedValues.empty()) {
            return;
        }

        const std::string terminator =
                generationConfig.tool_call_name_terminator.empty()
                ? "\"" : generationConfig.tool_call_name_terminator;
        std::unique_lock<std::mutex> lock(toolCallConstraintCacheMutex, std::defer_lock);
        ToolCallConstraintCache *cache = nullptr;
        ToolCallConstraintCache::Key key;
        if (UseGpuToolCallConstraints()) {
            lock.lock();
            auto &tokenizer = weight.tokenizer;
            if (!toolCallConstraintCache || toolCallConstraintCache->decodedTokens.size() !=
                    tokenizer.tokenToStringDict.size() ||
                toolCallConstraintCache->vocabularyRevision != tokenizer.GetVocabularyRevision() ||
                toolCallConstraintCache->byteAsChar != tokenizer.byteAsChar ||
                toolCallConstraintCache->preTokenizer != tokenizer.preTokenizer) {
                toolCallConstraintCache = std::make_shared<ToolCallConstraintCache>();
                toolCallConstraintCache->vocabularyRevision = tokenizer.GetVocabularyRevision();
                toolCallConstraintCache->byteAsChar = tokenizer.byteAsChar;
                toolCallConstraintCache->preTokenizer = tokenizer.preTokenizer;
                toolCallConstraintCache->decodedTokens.reserve(tokenizer.tokenToStringDict.size());
                for (const auto &item : tokenizer.tokenToStringDict)
                    toolCallConstraintCache->decodedTokens.emplace_back(item.first,
                        tokenizer.DecodeTokens(std::vector<int>{item.first}));
            }
            cache = toolCallConstraintCache.get();
            key = std::make_tuple(partial, terminator, allowedValues);
            auto found = cache->states.find(key);
            if (found != cache->states.end()) {
                generationConfig.tool_call_allowed_token_ids = found->second;
                return;
            }
        }
        std::vector<int> allowedIds;
        allowedIds.reserve(allowedValues.size() * 4);
        auto consider = [&](int tokenId, const std::string &tokenText) {
            if (IsToolCallEnumTokenAllowed(partial, tokenText, allowedValues, terminator))
                allowedIds.push_back(tokenId);
        };
        if (cache) {
            for (const auto &item : cache->decodedTokens) consider(item.first, item.second);
        } else {
            for (const auto &item : weight.tokenizer.tokenToStringDict)
                consider(item.first, weight.tokenizer.DecodeTokens(std::vector<int>{item.first}));
        }
        std::sort(allowedIds.begin(), allowedIds.end());
        allowedIds.erase(std::unique(allowedIds.begin(), allowedIds.end()), allowedIds.end());
        if (cache) {
            size_t bytes = partial.size() + terminator.size() + allowedIds.size() * sizeof(int);
            for (const auto &name : allowedValues) bytes += name.size() + sizeof(std::string);
            // Bound request-defined schemas/states; a miss always uses the original matcher.
            constexpr size_t maxBytes = 8 * 1024 * 1024;
            if (cache->states.size() >= 512 || cache->stateBytes + bytes > maxBytes) {
                cache->states.clear();
                cache->stateBytes = 0;
            }
            if (bytes <= maxBytes) {
                cache->states.emplace(std::move(key), allowedIds);
                cache->stateBytes += bytes;
            }
        }
        generationConfig.tool_call_allowed_token_ids = std::move(allowedIds);
    }

    void basellm::AdvanceToolCallGrammar(GenerationConfig &config, int tokenId) {
        config.tool_call_grammar_state = config.tool_call_grammar->AdvanceToken(
            config.tool_call_grammar_state, tokenId);
        AssertInFastLLM(config.tool_call_grammar_state >= 0, "Invalid MiMo tool grammar transition.");
        config.tool_call_token_mask.reset();
    }

    bool basellm::CommitGeneratedToken(ResponseContext &ctx, int token, int maxTotalLens) {
        if (token == eos_token_id || eos_token_ids.count(token) || ctx.generationConfig.stop_token_ids.count(token)) {
            ctx.isEnding = true;
            ctx.TryRecord(this);
            return false;
        }
        UpdateToolCallConstraintState(&ctx, token);
        if (ctx.curTokens && ctx.currentTokens.size() == 1) ctx.currentTokens.front() = token;
        else ctx.currentTokens = std::vector<int>{token};
        ctx.resultTokenQueue.push(token);
        ctx.allTokens.push_back(token);
        if (ctx.generationConfig.NeedsTokenHistory()) ctx.tokens.Push(token);
        ++ctx.curTokens;
        if (ctx.curTokens == ctx.generationConfig.output_token_limit ||
            (maxTotalLens > 0 && ctx.allTokens.size() >= size_t(maxTotalLens)) ||
            ctx.allTokens.size() >= size_t(max_positions)) {
            ctx.isEnding = true;
            ctx.TryRecord(this);
        }
        return true;
    }

    void basellm::UpdateToolCallConstraintState(ResponseContext *context, int tokenId) {
        if (context && context->generationConfig.tool_call_grammar && tokenId >= 0) {
            AdvanceToolCallGrammar(context->generationConfig, tokenId);
            return;
        }
        if (context == nullptr ||
            (!context->generationConfig.tool_call_name_constraint_enabled &&
             !context->generationConfig.tool_call_parameter_name_constraint_enabled) ||
            tokenId < 0) {
            return;
        }
        AdvanceToolCallConstraintText(context->toolCallConstraintGeneratedText, tokenId);
    }

    void basellm::AdvanceToolCallConstraintText(std::string &text, int tokenId) {
        if (tokenId < 0) return;
        text += this->weight.tokenizer.DecodeTokens(std::vector<int>{tokenId});
        const size_t maxTrackedBytes = 8192;
        if (text.size() > maxTrackedBytes) text.erase(0, text.size() - maxTrackedBytes);
    }

    void basellm::RemoveResponseContext(int handleId) {
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        if (context != nullptr) {
            if (context->isAbort.load(std::memory_order_acquire) &&
                context->pagedPageOwnerLease) {
                context->pagedPageOwnerLease->cancelled.store(
                    true, std::memory_order_release);
            }
            this->OnResponseContextRemoved(context);
        }
        responseContextDict.RemoveHandle(handleId);
    }

    void basellm::RegisterPagedPageOwners(PagedCacheManager *manager,
                                          const std::vector<int> &pages,
                                          const PagedCacheManager::RecycleRequestIdentity &identity) {
        if (manager == nullptr || pages.empty() || identity.requestGeneration == 0 ||
            !identity.ownerLease) {
            return;
        }
        std::vector<std::pair<int, long long>> timestampedPages;
        {
            std::lock_guard<std::mutex> managerLock(manager->pageIndexLocker);
            timestampedPages.reserve(pages.size());
            for (int page : pages) {
                if (page >= 0 && page < (int)manager->pageTimestamp.size()) {
                    timestampedPages.emplace_back(page, manager->pageTimestamp[page]);
                }
            }
        }
        std::lock_guard<std::mutex> lock(this->pagedPageOwnerMutex);
        for (const auto &entry : timestampedPages) {
            const auto key = std::make_pair(manager, entry.first);
            auto found = this->pagedPageOwners.find(key);
            if (found == this->pagedPageOwners.end() ||
                found->second.pageTimestamp != entry.second) {
                PagedPageOwnerRecord owner;
                owner.identity = identity;
                owner.pageTimestamp = entry.second;
                this->pagedPageOwners[key] = std::move(owner);
            }
        }
    }

    bool basellm::PeekPagedPageOwner(
            PagedCacheManager *manager, int pageIndex,
            PagedCacheManager::RecycleRequestIdentity &identity) {
        if (manager == nullptr || pageIndex < 0) return false;
        std::lock_guard<std::mutex> lock(this->pagedPageOwnerMutex);
        auto found = this->pagedPageOwners.find({manager, pageIndex});
        if (found == this->pagedPageOwners.end()) return false;
        identity = found->second.identity;
        return true;
    }

    bool basellm::ErasePagedPageOwner(
            PagedCacheManager *manager, int pageIndex,
            const PagedCacheManager::RecycleRequestIdentity &expected) {
        if (manager == nullptr || pageIndex < 0) return false;
        std::lock_guard<std::mutex> lock(this->pagedPageOwnerMutex);
        auto found = this->pagedPageOwners.find({manager, pageIndex});
        if (found == this->pagedPageOwners.end()) return false;
        const auto &actual = found->second.identity;
        if (actual.requestId != expected.requestId ||
            actual.requestGeneration != expected.requestGeneration ||
            actual.ownerLease != expected.ownerLease) {
            return false;
        }
        this->pagedPageOwners.erase(found);
        return true;
    }

    bool basellm::TakePagedPageOwner(PagedCacheManager *manager, int pageIndex,
                                     PagedCacheManager::RecycleRequestIdentity &identity) {
        if (manager == nullptr || pageIndex < 0) return false;
        std::lock_guard<std::mutex> lock(this->pagedPageOwnerMutex);
        auto found = this->pagedPageOwners.find({manager, pageIndex});
        if (found == this->pagedPageOwners.end()) return false;
        identity = found->second.identity;
        this->pagedPageOwners.erase(found);
        return true;
    }

    void ResponseContext::TryRecordPagedCache(basellm *model) {
        auto *detail = inference_trace::CurrentDetail();
        inference_trace::DetailSpan recordTrace("record.model_history", detail);
        if (model->kvMemConfig.enabled && !model->SupportsKvMemPrefixCache()) return;
        if (model->DeferHistoryCacheRestore()) model->TryRecordResponseContext(this);
        recordTrace.Stop();
        PublishPagedCacheTables(model);
    }

    uint64_t ResponseContext::HashPrefixPage(const std::vector<int> &tokens, size_t offset, int pageLen) const {
        const int *page = tokens.data() + offset;
        auto image = std::lower_bound(prefixImages.begin(), prefixImages.end(), offset,
            [](const PrefixImage &entry, size_t pos) { return size_t(entry.first) < pos; });
        if (image == prefixImages.end() || size_t(image->first) >= offset + pageLen)
            return PagedCacheManager::HashTokenPage(page, pageLen);
        std::vector<int> key(page, page + pageLen);
        for (; image != prefixImages.end() && size_t(image->first) < offset + pageLen; ++image) {
            key.push_back(image->first - int(offset));
            key.insert(key.end(), image->second.begin(), image->second.end());
        }
        return PagedCacheManager::HashTokenPage(key.data(), key.size());
    }

    void ResponseContext::PublishPagedCacheTables(basellm *model) {
        auto *detail = inference_trace::CurrentDetail();
        inference_trace::DetailSpan recordTrace("record.descriptor_scan", detail);
        if (!CanUsePagedPrefixCache() && prefixImages.empty()) {
            return;
        }
        bool hasLinearAttentionCache = false;
        bool hasBoundedAttentionCache = false;
        for (int i = 0; i < (int)this->pastKeyValues.size(); i++) {
            auto &kvFirst = this->pastKeyValues[i].first;
            auto &kvSecond = this->pastKeyValues[i].second;
            if (kvFirst.isLinearAttention || kvSecond.isLinearAttention) {
                hasLinearAttentionCache = true;
            }
            if (model != nullptr &&
                model->GetKVCacheRetainedTokens(i) >= 0) {
                hasBoundedAttentionCache = true;
            }
        }
        bool recordedPrefixExtra =
            model != nullptr && model->TryRecordPagedPrefixCacheExtra(this);
        if ((hasLinearAttentionCache || hasBoundedAttentionCache) &&
            !recordedPrefixExtra) {
            return;
        }

        std::function<int(const Data&)> pagedCacheTokenLen =
                [&](const Data &cache) -> int {
            if (cache.multiDeviceData && !cache.multiDeviceDatas.empty()) {
                int minLocalLen = INT_MAX;
                bool foundLocal = false;
                for (const auto &it : cache.multiDeviceDatas) {
                    if (it.second == nullptr) {
                        continue;
                    }
                    int localLen = pagedCacheTokenLen(*it.second);
                    if (localLen <= 0) {
                        return 0;
                    }
                    minLocalLen = std::min(minLocalLen, localLen);
                    foundLocal = true;
                }
                return foundLocal ? minLocalLen : 0;
            }
            if (!cache.isPagedKVCache || cache.pagedKVCacheData == nullptr ||
                cache.pageIndex.empty() || cache.pageLen <= 0) {
                return 0;
            }
            return ((int)cache.pageIndex.size() - 1) * cache.pageLen +
                   cache.lastPageLen;
        };

        // Bounded caches contain a suffix after compaction, not page zero of the
        // token sequence.  Use an unbounded attention layer to identify the
        // reusable prefix length and only put a bounded layer into the trie when
        // its physical page chain still covers that complete prefix (the CUDA
        // Graph path deliberately keeps those chains token-growing).
        int reusablePrefixLen = INT_MAX;
        bool foundUnboundedCache = false;
        if (model != nullptr) {
            for (int i = 0; i < (int)this->pastKeyValues.size(); i++) {
                if (model->GetKVCacheRetainedTokens(i) >= 0) {
                    continue;
                }
                int keyLen = pagedCacheTokenLen(this->pastKeyValues[i].first);
                int valueLen = pagedCacheTokenLen(this->pastKeyValues[i].second);
                if (keyLen > 0 && valueLen > 0) {
                    reusablePrefixLen = std::min(
                        reusablePrefixLen, std::min(keyLen, valueLen));
                    foundUnboundedCache = true;
                }
            }
        }
        if (!foundUnboundedCache) {
            reusablePrefixLen = 0;
        }

        CheckpointTrace("record_begin", (long long)this->allTokens.size(),
                        (long long)this->pastKeyValues.size());
        // Record the ready event on the model's persistent producer streams,
        // before any page is made recyclable in the trie.
        model->RecordPagedPrefixProducerEvents();
        CheckpointTrace("record_producer_events_done");
        const bool recordOptFast = RecordOptFastEnabled();
        SharedPageHashes sharedPageHashes;
        recordTrace.Next("record.paged_publish");
        std::map<int, std::vector<uint64_t>> recordHashes;
        const bool reuseHashes = prefixImages.empty() && prefillPreview && !prefillPreview->pageHashes.empty() && prefillPreview->tokens == allTokens;
        std::vector<PagedCacheBatchExecutor::BorrowedPublication> publications;
        std::function<void(Data&)> recordPagedCache = [&](Data &cache) {
            if (cache.multiDeviceData && !cache.multiDeviceDatas.empty()) {
                bool recordedLocal = false;
                for (auto &it : cache.multiDeviceDatas) {
                    if (it.second != nullptr) {
                        recordPagedCache(*it.second);
                        recordedLocal = true;
                    }
                }
                if (recordedLocal) {
                    return;
                }
            }
            if (cache.pagedKVCacheData != nullptr && !cache.pageIndex.empty() &&
                cache.pagedKVCacheData->type == PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE) {
                PagedCacheManager *recordManager = cache.pagedKVCacheData;
                const bool ledgerManager = recordManager->onRecordPage || recordManager->onRecyclePage;
                if (this->multimodalInput.empty() && !ledgerManager && !recordOptFast) {
                    // Text pages of a manager without a page ledger: publish the same page
                    // hashes in parallel after the scan (upstream batch path). A ledger needs
                    // token-based records and owner registration, handled below.
                    inference_trace::DetailSpan descriptorTrace("record.page_copy_hash", detail);
                    const int pageLen = cache.pagedKVCacheData->pageLen;
                    const size_t pages = cache.pageIndex.size() - (cache.lastPageLen < cache.pageLen);
                    const std::vector<uint64_t> *hashes = nullptr;
                    if (reuseHashes) {
                        auto cached = prefillPreview->pageHashes.find(pageLen);
                        if (cached != prefillPreview->pageHashes.end()) hashes = &cached->second;
                    }
                    if (!hashes) {
                        auto &computed = recordHashes[pageLen];
                        const size_t count = std::min(allTokens.size() / pageLen, pages);
                        for (size_t i = computed.size(); i < count; ++i)
                            computed.push_back(HashPrefixPage(allTokens, i * pageLen, pageLen));
                        hashes = &computed;
                    }
                    if (detail) detail->Count("record.page_count", pages);
                    publications.push_back({cache.pagedKVCacheData, hashes, &cache});
                } else {
                    if (this->multimodalInput.empty()) {
                        if (recordOptFast) {
                            // RECORDOPT: the text range is the same for every
                            // manager of this checkpoint, so hash it once. The
                            // manager validates the hashes and falls back to its
                            // inline computation if anything differs.
                            PagedCacheManager *manager = cache.pagedKVCacheData;
                            const PagedCacheManager::PageHashes *hashes = sharedPageHashes.Get(
                                this->allTokens, manager->pageLen,
                                manager->onRecordPage || manager->onRecyclePage);
                            manager->RecordRangePrehashed(this->allTokens.data(),
                                                          this->allTokens.size(),
                                                          cache.pageIndex, nullptr, *hashes);
                        } else {
                            cache.pagedKVCacheData->Record(this->allTokens, cache.pageIndex);
                        }
                    } else {
                        // Do not publish uncomputed prompt tokens during a chunked prefill.
                        const int length = std::min((int)this->allTokens.size(), pagedCacheTokenLen(cache));
                        std::vector<int> committed(this->allTokens.begin(), this->allTokens.begin() + length);
                        cache.pagedKVCacheData->Record(committed, cache.pageIndex, PrefixCachePageKeys());
                    }
                    // A-3: capture the owning request at the moment its pages are
                    // published, never later at eviction time.
                    if (model != nullptr && this->pagedPageOwnerLease &&
                        this->pagedPageOwnerLease->generation != 0) {
                        PagedCacheManager::RecycleRequestIdentity owner;
                        owner.requestId = this->requestId;
                        owner.requestGeneration = this->pagedPageOwnerLease->generation;
                        owner.ownerLease = this->pagedPageOwnerLease;
                        model->RegisterPagedPageOwners(cache.pagedKVCacheData,
                                                       cache.pageIndex, owner);
                    }
                }
            }
        };
        for (int i = 0; i < (int)this->pastKeyValues.size(); i++) {
            auto &kvFirst = this->pastKeyValues[i].first;
            auto &kvSecond = this->pastKeyValues[i].second;
            if (model != nullptr && model->GetKVCacheRetainedTokens(i) >= 0 &&
                (reusablePrefixLen <= 0 ||
                 pagedCacheTokenLen(kvFirst) < reusablePrefixLen ||
                 pagedCacheTokenLen(kvSecond) < reusablePrefixLen)) {
                continue;
            }
            CheckpointTrace("record_layer", i, reusablePrefixLen);
            recordPagedCache(kvFirst);
            recordPagedCache(kvSecond);
            CheckpointTrace("record_layer_done", i);
        }
        CheckpointTrace("record_end", (long long)this->allTokens.size());
        // Hashes are complete and stable before workers access them. Each
        // manager retains its lock, page-generation checks and publication LRU.
        model->pagedCacheExecutor.PublishBorrowed(publications, GetThreads());
    }

    PagedCacheManager* basellm::GetPagedKVCacheManager(int layerIndex, bool isKey) const {
        if (layerIndex < 0) {
            return nullptr;
        }
        return GetPagedCacheManager(layerIndex * 2 + (isKey ? 0 : 1));
    }

    std::vector<std::pair<int, PagedCacheManager*> > basellm::GetPagedKVCacheManagers(int layerIndex, bool isKey) const {
        std::vector<std::pair<int, PagedCacheManager*> > ret;
        PagedCacheManager *manager = this->GetPagedKVCacheManager(layerIndex, isKey);
        if (manager != nullptr) {
            int device = -1;
            Data *managerData = (Data*)manager;
            if (!managerData->dataDeviceIds.empty()) {
                device = managerData->dataDeviceIds[0];
            }
            ret.push_back(std::make_pair(device, manager));
        }
        return ret;
    }

    bool basellm::TryRecordPagedPrefixCacheExtra(ResponseContext *context) {
        (void)context;
        return false;
    }

    void basellm::RecordPagedPrefixProducerEvents() {}

    int basellm::QueryPagedPrefixCacheExtra(ResponseContext *context, int maxCachedLen) const {
        (void)context;
        return maxCachedLen;
    }

    bool basellm::RestorePagedPrefixCacheExtra(ResponseContext *context, int cachedLen) const {
        (void)context;
        (void)cachedLen;
        return true;
    }

    PastKVCacheMemory::PastKVCacheMemory(const std::vector <int> &inputToken, int tokens, long long flushTime, std::vector<std::pair<Data, Data> > *kv) {
        this->inputToken = inputToken;
        this->tokens = tokens;
        this->flushTime = flushTime;
        this->recordTimes = 1;
        auto dataType = (*kv)[0].first.dataType;
        for (int i = 0; i < kv->size(); i++) {
            this->kv.push_back(std::make_pair(Data(dataType), Data(dataType)));
        }
        for (int i = 0; i < kv->size(); i++) {
            this->kv[i].first.CopyFrom((*kv)[i].first);
            this->kv[i].second.CopyFrom((*kv)[i].second);

            if (GetHistoryCacheInCPU()) {
                this->kv[i].first.ToDevice(DataDevice::CPU);
                this->kv[i].first.lockInCPU = true;
                this->kv[i].second.ToDevice(DataDevice::CPU);
                this->kv[i].second.lockInCPU = true;
            }
        }
    }

    void PastKVCacheManager::SetMaxRecordNum(int maxRecordNum) {
        std::lock_guard <std::mutex> lock(this->locker);
        this->maxRecordNum = maxRecordNum;
    }

    void PastKVCacheManager::Record(const std::vector <int> &inputToken, int tokens, std::vector<std::pair<Data, Data> > *kv) {
        bool isLinear = false;
        for (int i = 0; i < kv->size(); i++) {
            if ((*kv)[i].first.isLinearAttention) {
                isLinear = true;
                break;
            }
        }
        std::lock_guard <std::mutex> lock(this->locker);
        if (this->memorys.find(inputToken) != this->memorys.end()) {
            this->memorys[inputToken]->recordTimes++;
            this->memorys[inputToken]->flushTime = ++flushTime;
            return;
        }

        std::vector <int> replaceCache;
        if (!isLinear) {
            for (auto &it : this->memorys) {
                // 如果当前inputToken覆盖了某一个cahce 90%以上的前缀，那么直接替换掉
                int lcp = 0;
                for (int i = 0; i < it.first.size() && i < inputToken.size(); i++) {
                    if (it.first[i] == inputToken[i]) {
                        lcp++;
                    } else {
                        break;
                    }
                }
                if (lcp > (int)it.first.size() * 9 / 10) {
                    replaceCache = it.first;
                }
            }
        }
        if (replaceCache.size() > 0) {
            delete this->memorys[replaceCache];
            this->memorys.erase(this->memorys.find(replaceCache));
        }
        if (this->memorys.size() >= this->maxRecordNum) {
            std::vector <int> eraseToken;
            long long minFlushTime = (1LL << 60);
            for (auto &it : this->memorys) {
                if (it.second->flushTime < minFlushTime) {
                    minFlushTime = it.second->flushTime;
                    eraseToken = it.first;
                }
            }
            delete this->memorys[eraseToken];
            this->memorys.erase(this->memorys.find(eraseToken));
        }

        this->memorys[inputToken] = new PastKVCacheMemory(inputToken, tokens, ++flushTime, kv);
    }

    void PastKVCacheManager::Remove(const std::vector <int> &inputToken) {
        std::lock_guard <std::mutex> lock(this->locker);
        if (this->memorys.find(inputToken) != this->memorys.end()) {
            if ((--this->memorys[inputToken]->recordTimes) <= 0) {
                delete this->memorys[inputToken];
                this->memorys.erase(this->memorys.find(inputToken));
            }
        }
    }

    std::pair <PastKVCacheMemory*, int> PastKVCacheManager::Get(const std::vector <int> &inputToken) {
        bool isLinear = false;
        if (this->memorys.size() > 0) {
            auto &kv = this->memorys.begin()->second->kv;
            for (int i = 0; i < kv.size(); i++) {
                if (kv[i].first.isLinearAttention) {
                    isLinear = true;
                    break;
                }
            }
        }
        std::lock_guard <std::mutex> lock(this->locker);
        int maxPrefixToken = 0;
        PastKVCacheMemory *ret = nullptr;
        for (auto &it : this->memorys) {
            const std::vector <int> &cur = it.first;
            int match = 0;
            for (int i = 0; i < cur.size() && i < inputToken.size(); i++) {
                if (inputToken[i] == cur[i]) {
                    match = i + 1;
                } else {
                    break;
                }
            }
            if (isLinear && match != cur.size()) {
                continue;
            }
            if (match > maxPrefixToken) {
                maxPrefixToken = match;
                ret = it.second;
            }
        }
        if (ret != nullptr) {
            ret->flushTime = ++this->flushTime;
        }
        maxPrefixToken = std::min(maxPrefixToken, (int)inputToken.size() - 1);
        return std::make_pair(ret, maxPrefixToken);
    }

    void PastKVCacheManager::Unlock() {
        locker.unlock();
    }

    void basellm::ShutdownRuntime() {
        StopPD();
        {
            std::lock_guard<std::mutex> guard(dictLocker);
            this->isFree = true;
        }
        NotifyResponseReady();

        std::thread *loop = nullptr;
        {
            std::lock_guard<std::mutex> guard(mainLoopLocker);
            loop = this->mainLoop;
            this->mainLoop = nullptr;
        }
        if (loop != nullptr) {
            if (loop->joinable()) {
                loop->join();
            }
            delete loop;
        }

        {
            std::lock_guard<std::mutex> guard(responseContextDict.locker);
            for (auto &item : responseContextDict.dicts) {
                this->OnResponseContextRemoved(item.second);
                delete item.second;
            }
            responseContextDict.dicts.clear();
        }
    }

    basellm::~basellm() {
        ShutdownRuntime();
        this->weight.ReleaseWeight();
    }

    std::map <std::string, std::vector <std::pair <std::string, DataType> > >
                basellm::GetTensorMap(const std::vector <std::string> &tensorNames) {
        std::map <std::string, std::vector <std::pair <std::string, DataType> > > ret;
        for (auto &name : tensorNames) {
            std::string realName = name;
            if (StringEndWith(name, ".qweight")) {
                realName = name.substr(0, name.size() - 7) + "weight";
            } else if (StringEndWith(name, ".weight_packed")) {
                realName = name.substr(0, name.size() - strlen(".weight_packed")) + ".weight";
            }
            WeightType weightType = this->weight.GetWeightType(realName);
            DataType dataType = DataType::DATA_AUTO_NONE;
            if (weightType == WeightType::LINEAR) {
                dataType = DataType::DATA_AUTO_LINEAR;
                if (this->cantQuantLinears.find(realName) != this->cantQuantLinears.end()) {
                    dataType = DataType::FLOAT16;
                }
            } else if (weightType == WeightType::EMBEDDING) {
                dataType = DataType::DATA_AUTO_EMBEDDING;
            }
            ret[name].push_back(std::make_pair(realName, dataType));
        }
        return ret;
    }

    std::string basellm::Response(const std::string &oriInput, RuntimeResult retCb,
                                  const fastllm::GenerationConfig &generationConfig) {
        std::string input = oriInput;
        if (this->saveHistoryChat) {
            if (lastKeyValues != nullptr) {
                if (input.size() < lastPrompt.size() || (input.substr(0, lastPrompt.size()) != lastPrompt)) {
                    lastPrompt = "";
                    lastPromptTokens = 0;
                    delete lastKeyValues;
                    lastKeyValues = nullptr;
                } else {
                    input = input.substr(lastPrompt.size());
                }
            }
        } else {
            lastPrompt = "";
            lastPromptTokens = 0;
            delete lastKeyValues;
            lastKeyValues = nullptr;
        }

        //printf("lastPrompt = %s\n", lastPrompt.c_str());
        //printf("input = %s\n", input.c_str());

#ifdef USE_CUDA
        FastllmCudaClearBigBuffer();
#endif
        std::string prompt = input;
#ifdef PY_API
        size_t pos = input.rfind("time_stamp:");
        prompt = (generationConfig.enable_hash_id && pos != -1) ? input.substr(0, pos) : input;
        size_t hash_id = std::hash<std::string>{}(input);
#endif
        Data inputIds, attentionMask, positionIds;

        Data inputTokenData = this->weight.tokenizer.Encode(prompt);
        LastTokensManager tokens(1, generationConfig.last_n <= 0 ? max_positions : generationConfig.last_n);
        std::vector<std::vector<float> > inputTokens;
        inputTokens.resize(1);
        for (int i = 0; i < inputTokenData.Count(0); i++) {
            inputTokens[0].push_back(((float *) inputTokenData.cpuData)[i]);
            if (generationConfig.last_n <= 0)
                tokens.units[0].Push((int) ((float *) inputTokenData.cpuData)[i]);
        }

        if (lastKeyValues == nullptr) {
            lastKeyValues = new std::vector<std::pair<Data, Data> >();
            for (int i = 0; i < block_cnt; i++) {
                lastKeyValues->push_back(std::make_pair(Data(this->kvCacheDataType), Data(this->kvCacheDataType)));
                lastKeyValues->back().first.SetKVCache();
                lastKeyValues->back().second.SetKVCache();
            }
        }

        std::vector<std::pair<Data, Data> > &pastKeyValues = (*lastKeyValues);
        std::string retString = "";
        std::vector<float> results;
        // LastTokensManager tokens(1, generationConfig.last_n);
        int promptLen = lastPromptTokens + inputTokens[0].size(), index = 0;
        int add_special_tokens = generationConfig.add_special_tokens? 1: 0;
        FillLLMInputs(inputTokens, {{"promptLen", promptLen}, {"index", index}, {"add_special_tokens", add_special_tokens}},
                      inputIds, attentionMask, positionIds);
        ToDataType(attentionMask, this->dataType);
        while (true) {
            auto st = std::chrono::system_clock::now();
            int ret = Forward(inputIds, attentionMask, positionIds, pastKeyValues, generationConfig, tokens);
            tokens.units[0].Push(ret);
            if (ret == eos_token_id
                || generationConfig.stop_token_ids.find(ret) != generationConfig.stop_token_ids.end()
                || eos_token_ids.find(ret) != eos_token_ids.end()) {
                break;
            }

            results.push_back(ret);
            std::string curString = weight.tokenizer.Decode(
                    Data(DataType::FLOAT32, {(int) results.size()}, results)).c_str();
            retString += curString;
            if (retCb)
#ifdef PY_API
            {
                if (generationConfig.enable_hash_id) {
                    std::stringstream ss;
                    ss << retString << "hash_id:"<<hash_id;
                    retCb(index, pybind11::bytes(ss.str()));
                } else {
                    retCb(index, pybind11::bytes(retString));
                }
            }
#else
                retCb(index, curString.c_str());
#endif
            index++;
            fflush(stdout);
            results.clear();

            inputTokens[0] = std::vector<float> {(float)ret};
            FillLLMInputs(inputTokens, {{"promptLen", promptLen}, {"index", index}, {"add_special_tokens", add_special_tokens}},
                          inputIds, attentionMask, positionIds);
            ToDataType(attentionMask, this->dataType);
            if (index == generationConfig.output_token_limit) {
                break;
            }
            // printf("len = %d, spend %f s.\n", len, GetSpan(st, std::chrono::system_clock::now()));
        }
        if (retCb)
#ifdef PY_API
        {
            if(generationConfig.enable_hash_id){
                std::stringstream ss;
                ss << retString << "hash_id:"<<hash_id;
                retCb(-1, pybind11::bytes(ss.str()));
            }else{
                retCb(-1, pybind11::bytes(retString));
            }
        }
#else
            retCb(-1, retString.c_str());
#endif

        lastPrompt += (input + retString);
        lastPromptTokens = promptLen + index;
        return retString;
    }

    void basellm::ResponseBatch(const std::vector<std::string> &inputs, std::vector<std::string> &outputs,
                                RuntimeResultBatch retCb, const fastllm::GenerationConfig &generationConfig) {
#ifdef USE_CUDA
        FastllmCudaClearBigBuffer();
#endif
#ifdef PY_API
        std::vector<std::string> prompts;
        std::vector < size_t > hash_ids;
        for (auto _input: inputs){
            size_t hash_id = std::hash<std::string>{}(_input);
            hash_ids.push_back(hash_id);

            size_t pos = _input.rfind("time_stamp:");
            std::string prompt = (generationConfig.enable_hash_id && pos != -1) ? _input.substr(0, pos) : _input;
            prompts.push_back(prompt);
        }
#else
        std::vector<std::string> prompts = inputs;
#endif
        // 1. first
        Data inputIds, attentionMask, positionIds;

        int batch = prompts.size();
        outputs.clear();
        outputs.resize(batch, "");

        LastTokensManager tokensManager(batch, generationConfig.last_n <= 0 ? max_positions : generationConfig.last_n);
        std::vector<std::vector<float> > inputTokens;
        inputTokens.resize(batch);

        for (int i = 0; i < batch; i++) {
            Data now = this->weight.tokenizer.Encode(prompts[i]);
            for (int j = 0; j < now.Count(0); j++) {
                inputTokens[i].push_back(((float *) now.cpuData)[j]);
                if (generationConfig.last_n <= 0)
                    tokensManager.units[i].Push((int) ((float *)now.cpuData)[j]);
            }
        }

        std::vector <std::pair <Data, Data> > pastKeyValues;
        for (int i = 0; i < block_cnt; i++) {
            pastKeyValues.push_back(std::make_pair(Data(this->kvCacheDataType),
                                                   Data(this->kvCacheDataType)));
            pastKeyValues.back().first.SetKVCache();
            pastKeyValues.back().second.SetKVCache();
        }

        std::vector <std::map <std::string, int> > params;
        params.resize(batch);
        for (int i = 0; i < batch; i++) {
            params[i]["promptLen"] = (int)inputTokens[i].size();
        }
        params[0]["index"] = 0;
        int index = 0;
        params[0]["add_special_tokens"] = generationConfig.add_special_tokens? 1: 0;

        // LastTokensManager tokensManager (batch, generationConfig.last_n);
        std::vector <bool> isEnding = std::vector <bool> (batch, false);
        FillLLMInputsBatch(inputTokens, params, inputIds, attentionMask, positionIds);
        ToDataType(attentionMask, this->dataType);
        while (true) {
            auto st = std::chrono::system_clock::now();
// ClearProfiler();
            std::vector <int> ret = ForwardBatch(batch, inputIds, attentionMask, positionIds, pastKeyValues,
                                                 generationConfig, tokensManager);
// PrintProfiler();
            for (int i = 0; i < batch; i++) {
                tokensManager.units[i].Push(ret[i]);
            }
            std::vector <float> fret;
            std::vector <float> results;
            int endingCount = 0;
            std::vector <std::string> curStrings;
            for (int i = 0; i < batch; i++) {
                fret.push_back(ret[i]);
                inputTokens[i] = std::vector <float> {(float)ret[i]};
                if (ret[i] == eos_token_id || eos_token_ids.find(ret[i]) != eos_token_ids.end()) {
                    isEnding[i] = true;
                } else {
                    auto itStopTk = generationConfig.stop_token_ids.find(ret[i]);
                    if (itStopTk != generationConfig.stop_token_ids.end()) {
                        isEnding[i] = true;
                    }
                }
                if (isEnding[i]) {
                    curStrings.push_back("");
                    endingCount++;
                    continue;
                }
                results.push_back(ret[i]);
                std::string curString = weight.tokenizer.Decode(
                        Data(DataType::FLOAT32, {(int) results.size()}, results)).c_str();
                outputs[i] += curString;
                curStrings.push_back(curString);
                results.clear();
            }

            if (endingCount == batch) {
                break;
            }
            if (retCb)
#ifdef PY_API
            {
                if (generationConfig.enable_hash_id) {
                    std::vector<pybind11::bytes> rtnStrings;
                    for (size_t i=0; i<batch; i++){
                        std::stringstream ss;
                        ss << curStrings[i] << "hash_id:" << hash_ids[i];
                        rtnStrings.push_back(pybind11::bytes(ss.str()));
                    }
                    retCb(index, rtnStrings);
                } else {
                    std::vector<pybind11::bytes> rtnStrings;
                    for (size_t i=0; i<batch; i++){
                        std::stringstream ss;
                        ss << curStrings[i];
                        rtnStrings.push_back(pybind11::bytes(ss.str()));
                    }
                    retCb(index, rtnStrings);
                }
            }
#else
                retCb(index, curStrings);
#endif
            index++;
            params[0]["index"] = index;
            FillLLMInputsBatch(inputTokens, params, inputIds, attentionMask, positionIds);
            ToDataType(attentionMask, this->dataType);
            // printf("len = %d, spend %f s.\n", len, GetSpan(st, std::chrono::system_clock::now()));

            if (index == generationConfig.output_token_limit) {
                break;
            }
        }
        if (retCb)
#ifdef PY_API
        {
            if (generationConfig.enable_hash_id) {
                std::vector<pybind11::bytes> rtnStrings;
                for (size_t i=0; i<batch; i++){
                    std::stringstream ss;
                    ss << outputs[i] << "hash_id:" << hash_ids[i];
                    rtnStrings.push_back(pybind11::bytes(ss.str()));
                }
                retCb(-1, rtnStrings);
            } else {
                std::vector<pybind11::bytes> rtnStrings;
                for (size_t i=0; i<batch; i++){
                    std::stringstream ss;
                    ss << outputs[i];
                    rtnStrings.push_back(pybind11::bytes(ss.str()));
                }
                retCb(-1, rtnStrings);
            }
        }
#else
            retCb(-1, outputs);
#endif
    }

    int basellm::Forward(const fastllm::Data &inputIds, const fastllm::Data &attentionMask,
                         const fastllm::Data &positionIds,
                         std::vector<std::pair<Data, Data>> &pastKeyValues,
                         const fastllm::GenerationConfig &generationConfig,
                         const fastllm::LastTokensManager &lastTokens,
                         std::vector <float> *logits) {
        printf("Unsupport forward.\n");
        exit(0);
    }

    std::vector<int> basellm::ForwardBatch(int batch, const fastllm::Data &inputIds, const fastllm::Data &attentionMask,
                                           const fastllm::Data &positionIds,
                                           std::vector<std::pair<Data, Data>> &pastKeyValues,
                                           const fastllm::GenerationConfig &generationConfig,
                                           const fastllm::LastTokensManager &lastTokens,
                                           std::vector <std::vector <float>*> *retLogits) {
        printf("Unsupport forward batch.\n");
        exit(0);
    }

    std::vector<int> basellm::ForwardBatch(int batch, const fastllm::Data &inputIds,
                                           const std::vector<Data *> &attentionMask,
                          const std::vector<Data *> &positionIds, const std::vector<int> &seqLens,
                          std::vector<std::pair<Data *, Data *>> &pastKeyValues,
                          const std::vector<GenerationConfig> &generationConfigs,
                          const fastllm::LastTokensManager &lastTokens,
                          std::vector <std::vector <float>*> *logits) {
        std::vector <int> ret;
        int cur = 0;
        for (int i = 0; i < batch; i++) {
            std::vector<std::pair<Data, Data> > curKV;
            curKV.resize(this->block_cnt);
            for (int j = 0; j < this->block_cnt; j++) {
                Mul(*pastKeyValues[i * this->block_cnt + j].first, 1.0, curKV[j].first);
                Mul(*pastKeyValues[i * this->block_cnt + j].second, 1.0, curKV[j].second);
            }
            Data curInput;
            Split(inputIds, 1, cur, cur + seqLens[i], curInput);
            LastTokensManager curTokens;
            curTokens.units.push_back(lastTokens.units[i]);
            ret.push_back(this->Forward(curInput, *attentionMask[i], *positionIds[i], curKV, generationConfigs[i], curTokens));
            for (int j = 0; j < this->block_cnt; j++) {
                Mul(curKV[j].first, 1.0, *pastKeyValues[i * this->block_cnt + j].first);
                Mul(curKV[j].second, 1.0, *pastKeyValues[i * this->block_cnt + j].second);
            }
        }
        return ret;
    }

    std::vector<int> basellm::ForwardV2(int batch, const fastllm::Data &inputIds,
                                           const std::vector<Data *> &attentionMask,
                          const std::vector<Data *> &positionIds, const std::vector<int> &seqLens,
                          std::vector<std::pair<Data *, Data *>> &pastKeyValues,
                          const std::vector<GenerationConfig> &generationConfigs,
                          const fastllm::LastTokensManager &lastTokens,
                          std::vector <std::vector <float>*> *logits) {
        printf("Unsupport ForwardV2.\n");
        exit(0);
    }

    std::vector<int> basellm::ForwardGPU(int batch, const fastllm::Data &inputIds,
                                           const std::vector<Data *> &attentionMask,
                          const std::vector<Data *> &positionIds, const std::vector<int> &seqLens,
                          std::vector<std::pair<Data *, Data *>> &pastKeyValues,
                          const std::vector<GenerationConfig> &generationConfigs,
                          const fastllm::LastTokensManager &lastTokens,
                          std::vector <std::vector <float>*> *logits) {
        return ForwardV2(batch, inputIds, attentionMask, positionIds, seqLens,
                         pastKeyValues, generationConfigs, lastTokens, logits);
    }

    std::vector <int> basellm::ForwardMultimodal(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data> > &pastKeyValues,
                const std::map <std::string, std::vector <Data*> > &multimodalInput,
                const GenerationConfig &generationConfigs,
                const LastTokensManager &lastTokens,
                std::vector <std::vector <float>*> *logits) {
        printf("Unsupport multi modal forward.\n");
        exit(0);
    }

    static std::vector<int> ForwardMediaRequest(basellm *model, ResponseContext &ctx, const Data &ids,
            const Data &mask, const Data &positions, const GenerationConfig &config,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits) {
        if (!ctx.replayingKV || !ctx.curTokens)
            return model->ForwardMultimodal(ids, mask, positions, ctx.pastKeyValues, ctx.multimodalInput,
                                            config, history, logits);

        // Media features and M-RoPE metadata describe the original prompt. Rebuild
        // it first, then teacher-force only the text already published to the client.
        const int length = ids.dims.at(1), prompt = ctx.inputTokens;
        AssertInFastLLM(prompt > 0 && length == prompt + ctx.curTokens, "Incomplete multimodal replay history.");
        GenerationConfig prefill = config;
        // The replayed text is committed history, including after the media prompt ends.
        prefill.input_token_length = length;
        const int chunk = std::max(1, model->GetChunkedPrefillSize());
        std::vector<int> result;
        for (int start = 0; start < length;) {
            const int end = start ? start + std::min(chunk, length - start) : prompt;
            Data tokens, pos, partMask;
            SplitPrefillInput(ids, start, end - start, tokens);
            SplitPrefillInput(positions, start, end - start, pos);
            if (!mask.dims.empty()) {
                Data rows;
                Split(mask, -2, start, end, rows);
                Split(rows, -1, 0, end, partMask);
            }
            result = model->ForwardMultimodal(tokens, partMask, pos, ctx.pastKeyValues, ctx.multimodalInput,
                end == length ? config : prefill, history, end == length ? logits : nullptr);
            start = end;
        }
        return result;
    }

    std::vector<int> basellm::ForwardMultimodalContext(
            ResponseContext *context, const Data &inputIds,
            const Data &attentionMask, const Data &positionIds,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float>*> *logits) {
        return ForwardMultimodal(inputIds, attentionMask, positionIds,
            context->pastKeyValues, context->multimodalInput,
            generationConfig, lastTokens, logits);
    }
    // Manager topology is stable while one scheduling pass holds dictLocker.
    // Enumerate/deduplicate it once for all waiting prompts in that pass.
    struct ResidentPrefixManagers {
        bool initialized = false;
        PagedCacheManager *probe = nullptr;
        std::vector<PagedCacheManager *> managers;
        void Init(basellm *model, ResponseContext *ctx) {
            if (initialized) return;
            initialized = true;
            for (int li = 0; li < model->block_cnt && !probe; ++li) {
                if (model->GetKVCacheRetainedTokens(li) >= 0) continue;
                for (auto &ref : model->GetPagedKVCacheManagersForRequest(li, true, ctx))
                    if (ref.second) { probe = ref.second; break; }
            }
            const bool unboundedOnly = probe != nullptr;
            if (!probe) for (auto &ref : model->GetPagedKVCacheManagersForRequest(model->kvCacheId, true, ctx))
                if (ref.second) { probe = ref.second; break; }
            if (!probe || probe->pageLen <= 0) return;
            std::unordered_set<PagedCacheManager *> queried{probe};
            managers.push_back(probe);
            for (int li = 0; li < model->block_cnt; ++li) {
                if (unboundedOnly && model->GetKVCacheRetainedTokens(li) >= 0) continue;
                for (int part = 0; part < 2; ++part)
                    for (auto &ref : model->GetPagedKVCacheManagersForRequest(li, part == 0, ctx))
                        if (ref.second && ref.second->pageLen == probe->pageLen && queried.insert(ref.second).second)
                            managers.push_back(ref.second);
            }
        }
    };

    // Preview without restoring KV or companion state. References and endpoint
    // generations are checked afresh; only topology and immutable paths are reused.
    static int PreviewResidentPrefix(basellm *model, ResponseContext *ctx,
                                     PagedCacheManager *budgetManager, std::vector<int> &unreferenced,
                                     ResidentPrefixManagers &plan, PagedPrefixPreviewExecutor &executor) {
        auto *detail = inference_trace::CurrentDetail();
        inference_trace::DetailSpan previewTrace("preview.reset", detail);
        if (detail) detail->Count("preview.query_tokens", ctx->currentTokens.size());
        unreferenced.clear();
        if (!model->DeferHistoryCacheRestore() || ctx->cacheLen || !ctx->multimodalInput.empty() ||
            (model->kvMemConfig.enabled && !model->SupportsKvMemPrefixCache()) ||
            ctx->intParams.count("paged_prefix_restore_disabled")) return 0;
        if (!ctx->prefillPreview) ctx->prefillPreview.reset(new PrefillPrefixPreview());
        auto &preview = *ctx->prefillPreview;
        preview.Reset(ctx->currentTokens);
        previewTrace.Next("preview.managers");
        plan.Init(model, ctx);
        auto *probe = plan.probe;
        int length = 0;
        if (probe && probe->pageLen > 0) {
            previewTrace.Next("preview.page_hashes");
            const auto &hashes = preview.Hashes(probe->pageLen);
            if (detail) detail->Count("preview.manager_count", plan.managers.size());
            previewTrace.Next("preview.trie_queries");
            int pages = probe->PreviewPrefix(hashes, preview.matches[probe]);
            // A full prompt match must leave at least one token for logits.
            if ((size_t)pages * probe->pageLen >= ctx->currentTokens.size()) --pages;
            pages = executor.Query(plan.managers, hashes, preview.matches, pages, GetThreads());
            if (pages > 0) {
                previewTrace.Next("preview.model_history");
                length = model->PreviewPagedPrefixCacheExtra(ctx, pages * probe->pageLen, preview);
                previewTrace.Next("preview.reclaimable_pages");
                length = std::max(0, std::min(length, pages * probe->pageLen)) / probe->pageLen * probe->pageLen;
                if (length && budgetManager) {
                    if (budgetManager->pageLen != probe->pageLen ||
                        std::find(plan.managers.begin(), plan.managers.end(), budgetManager) == plan.managers.end() ||
                        !budgetManager->PreviewUnreferencedPrefixPages(preview.matches[budgetManager],
                            length / probe->pageLen, unreferenced, preview.budgetPath)) length = 0;
                }
            }
        }
        return std::max(0, std::min(length, (int)ctx->currentTokens.size() - 1));
    }

    // Both schedulers restore the same page references and model-specific
    // companion state. Called while scheduling is locked, between forwards.
    static PagedCacheManager *RestoreResidentPrefixImpl(basellm *model, ResponseContext *ctx, bool tryHost = true, int *fullMatch = nullptr, PDResidentPrefixHints *hints = nullptr) {
        if (fullMatch) *fullMatch = 0;
        if ((model->kvMemConfig.enabled && !model->SupportsKvMemPrefixCache()) || !ctx->CanUsePagedPrefixCache() || ctx->cacheLen != 0 ||
            ctx->intParams.count("paged_prefix_restore_disabled")) return nullptr;
        PagedCacheManager *probeManager = nullptr;
        bool queryUnboundedLayersOnly = false;
        for (int li = 0; li < model->block_cnt && probeManager == nullptr; li++) {
            if (model->GetKVCacheRetainedTokens(li) >= 0) {
                continue;
            }
            auto refs = model->GetPagedKVCacheManagersForRequest(li, true, ctx);
            for (auto &ref : refs) {
                if (ref.second != nullptr) {
                    probeManager = ref.second;
                    queryUnboundedLayersOnly = true;
                    break;
                }
            }
        }
        if (probeManager == nullptr) {
            auto probeRefs = model->GetPagedKVCacheManagersForRequest(
                model->kvCacheId, true, ctx);
            for (auto &ref : probeRefs) {
                if (ref.second != nullptr) {
                    probeManager = ref.second;
                    break;
                }
            }
        }
        if (probeManager != nullptr) {
            if (!ctx->prefillPreview) ctx->prefillPreview = std::make_unique<PrefillPrefixPreview>();
            auto &preview = *ctx->prefillPreview;
            preview.Reset(ctx->currentTokens);
            size_t common = 0;
            if (hints) {
                const size_t limit = std::min(preview.tokens.size(), hints->tokens.size());
                common = std::mismatch(preview.tokens.begin(), preview.tokens.begin() + limit,
                                       hints->tokens.begin()).first - preview.tokens.begin();
            }
            std::map<PagedCacheManager*, std::vector<int> > queriedPages;
            // vLLM prepare_load / SGLang inc_lock_ref: lookup and protection are
            // atomic with eviction (a background SSD promotion can allocate).
            // The lookup references are dropped when this restore returns; the
            // request takes its own references through Pick below.
            struct QueryLeases {
                decltype(queriedPages) &pages;
                ~QueryLeases() {
                    for (auto &entry : pages) entry.first->ReleasePageIndices(entry.second);
                }
            } queryLeases{queriedPages};
            auto queryManager = [&](PagedCacheManager *manager) -> std::vector<int>& {
                auto it = queriedPages.find(manager);
                if (it == queriedPages.end()) {
                    std::vector<int> pages;
                    if (ctx->multimodalInput.empty()) {
                        auto &match = preview.matches[manager];
                        if (hints && common >= size_t(manager->pageLen)) {
                            auto old = hints->matches.find(manager);
                            if (old != hints->matches.end() && old->second.pages > match.pages &&
                                size_t(old->second.pages) <= common / manager->pageLen)
                                match = old->second;
                        }
                        manager->QueryPrefix(preview.Hashes(manager->pageLen), match, pages, true);
                    } else {
                        // Media pages carry position/identity keys that text-page
                        // hashes cannot express; keep the keyed token lookup.
                        manager->Query(ctx->currentTokens, pages, ctx->PrefixCachePageKeys(), nullptr, true);
                    }
                    it = queriedPages.insert(std::make_pair(manager, std::move(pages))).first;
                }
                return it->second;
            };

            int minCachedPages = (int)queryManager(probeManager).size();
            if (minCachedPages > 0) {
                for (int li = 0; li < model->block_cnt; li++) {
                    if (queryUnboundedLayersOnly &&
                        model->GetKVCacheRetainedTokens(li) >= 0) {
                        continue;
                    }
                    for (int keyFlag = 0; keyFlag < 2; keyFlag++) {
                        bool isKey = keyFlag == 0;
                        auto refs = model->GetPagedKVCacheManagersForRequest(li, isKey, ctx);
                        for (auto &ref : refs) {
                            PagedCacheManager *manager = ref.second;
                            if (manager == nullptr || manager->pageLen != probeManager->pageLen) {
                                continue;
                            }
                            minCachedPages = std::min(minCachedPages,
                                    (int)queryManager(manager).size());
                        }
                    }
                }
            }

            if (hints) {
                // Only seed endpoints covered by confirmed input tokens. Keep the
                // shared portion in place when many requests hit the same prefix.
                const size_t length = size_t(minCachedPages) * probeManager->pageLen;
                hints->tokens.resize(std::min(common, length));
                hints->tokens.insert(hints->tokens.end(), preview.tokens.begin() + hints->tokens.size(),
                                     preview.tokens.begin() + length);
                hints->matches = preview.matches;
            }
            if (minCachedPages > 0) {
                int cachedLen = minCachedPages * probeManager->pageLen;
                if (cachedLen >= (int)ctx->currentTokens.size()) {
                    minCachedPages--;
                }
            }
            if (minCachedPages > 0) {
                int cachedLen = minCachedPages * probeManager->pageLen;
                if (fullMatch) *fullMatch = cachedLen;
                int extraCachedLen = model->QueryPagedPrefixCacheExtra(ctx, cachedLen);
                extraCachedLen = std::max(0, std::min(extraCachedLen, cachedLen));
                minCachedPages = extraCachedLen / probeManager->pageLen;
            }
            bool requery = false;
            if (tryHost && model->TryRestoreHostPrefix(*ctx, minCachedPages * probeManager->pageLen, requery))
                return probeManager;
            if (requery) {
                // Optional L2 staging may have recycled unreferenced GPU pages.
                // Never apply the directory entries observed before that attempt.
                ctx->prefillPreview.reset();
                return RestoreResidentPrefixImpl(model, ctx, false, fullMatch, hints);
            }
            if (minCachedPages > 0) {
                int cachedLen = minCachedPages * probeManager->pageLen;
                auto managerDevice = [](PagedCacheManager *manager) {
                    if (manager == nullptr) {
                        return -1;
                    }
                    Data *managerData = (Data*)manager;
                    if (managerData->dataDeviceIds.empty()) {
                        return -1;
                    }
                    return managerData->dataDeviceIds[0];
                };
                auto restoreOne = [&](Data &cache,
                                      PagedCacheManager *manager,
                                      const std::vector<int> &pages) {
                    if (manager == nullptr || (int)pages.size() < minCachedPages) {
                        return;
                    }
                    Data *managerData = (Data*)manager;
                    if (managerData->dims.size() < 4) {
                        return;
                    }
                    // Model-specific extra state may have
                    // restored a bounded fallback tail before
                    // this generic full-prefix restore. Drop
                    // that cache-owned reference before
                    // replacing its page chain; the snapshot
                    // keeps its own independent references.
                    if (cache.isPagedKVCache &&
                        cache.pagedKVCacheData != nullptr &&
                        !cache.pageIndex.empty()) {
                        cache.pagedKVCacheData->ReleasePageIndices(
                            cache.pageIndex);
                        cache.pageIndex.clear();
                        cache.lastPageLen = 0;
                    }
                    cache.isKVCache = true;
                    cache.isPagedKVCache = true;
                    cache.pagedKVCacheData = manager;
                    cache.pageLen = manager->pageLen;
                    cache.pageIndex.assign(pages.begin(), pages.begin() + minCachedPages);
                    manager->Pick(cache.pageIndex);
                    cache.lastPageLen = manager->pageLen;
                    cache.dataType = managerData->dataType;
                    cache.UpdateUnitSize();
                    cache.dataDevice = managerData->dataDevice;
                    cache.dataDeviceIds = managerData->dataDeviceIds;
                    int numHeads = managerData->dims[2];
                    int headDim = managerData->dims[3];
                    cache.Resize({numHeads, minCachedPages * manager->pageLen, headDim});
                };

                struct PagedCacheRestorePlan {
                    Data *cache = nullptr;
                    bool multiDevice = false;
                    std::vector<std::pair<int, PagedCacheManager*> > refs;
                };
                std::vector<PagedCacheRestorePlan> restorePlans;
                auto buildRestorePlan = [&](Data &cache,
                                            const std::vector<std::pair<int, PagedCacheManager*> > &refs,
                                            bool required) -> bool {
                    std::vector<std::pair<int, PagedCacheManager*> > validRefs;
                    for (auto ref : refs) {
                        if (ref.second == nullptr || ref.second->pageLen != probeManager->pageLen) {
                            continue;
                        }
                        Data *managerData = (Data*)ref.second;
                        if (managerData->dims.size() < 4) {
                            continue;
                        }
                        if ((int)queryManager(ref.second).size() < minCachedPages) {
                            continue;
                        }
                        validRefs.push_back(ref);
                    }
                    if (validRefs.empty()) {
                        return !required;
                    }

                    bool restoreAsMultiDevice =
                        cache.multiDeviceData ||
                        !cache.multiDeviceDatas.empty() ||
                        refs.size() > 1;
                    if (!restoreAsMultiDevice) {
                        restorePlans.push_back(
                            {&cache, false, std::move(validRefs)});
                        return true;
                    }

                    // TP cache restore is collective. Restoring only the
                    // ranks whose trie entries survived would leave the root
                    // metadata describing a subset while stale local caches
                    // and page references remain on the other ranks. Keep the
                    // model-specific fallback state unless every expected
                    // device can be restored together.
                    if (validRefs.size() != refs.size()) {
                        return !required;
                    }
                    std::set<int> restoreDevices;
                    for (auto &ref : validRefs) {
                        int device = ref.first >= 0
                            ? ref.first : managerDevice(ref.second);
                        if (device < 0 || !restoreDevices.insert(device).second) {
                            return !required;
                        }
                        ref.first = device;
                    }
                    std::set<int> currentDevices;
                    for (auto &it : cache.multiDeviceDatas) {
                        if (it.second != nullptr) {
                            currentDevices.insert(it.first);
                        }
                    }
                    if (currentDevices.empty()) {
                        for (int device : cache.dataDeviceIds) {
                            if (device >= 0) {
                                currentDevices.insert(device);
                            }
                        }
                    }
                    if (!currentDevices.empty() &&
                        currentDevices != restoreDevices) {
                        return !required;
                    }

                    restorePlans.push_back(
                        {&cache, true, std::move(validRefs)});
                    return true;
                };

                bool restorePlanReady = true;
                for (int li = 0; li < model->block_cnt; li++) {
                    auto &kvFirst = ctx->pastKeyValues[li].first;
                    auto &kvSecond = ctx->pastKeyValues[li].second;
                    bool unbounded = queryUnboundedLayersOnly &&
                        model->GetKVCacheRetainedTokens(li) < 0;
                    restorePlanReady =
                        buildRestorePlan(
                            kvFirst,
                            model->GetPagedKVCacheManagersForRequest(li, true, ctx),
                            unbounded && !kvFirst.isLinearAttention) &&
                        restorePlanReady;
                    restorePlanReady =
                        buildRestorePlan(
                            kvSecond,
                            model->GetPagedKVCacheManagersForRequest(li, false, ctx),
                            unbounded && !kvSecond.isLinearAttention) &&
                        restorePlanReady;
                }

                auto applyRestorePlan = [&](PagedCacheRestorePlan &plan) -> bool {
                    if (plan.cache == nullptr || plan.refs.empty()) {
                        return false;
                    }
                    Data &cache = *plan.cache;
                    if (!plan.multiDevice) {
                        restoreOne(cache, plan.refs[0].second,
                                   queryManager(plan.refs[0].second));
                        return true;
                    }

                    cache.multiDeviceData = true;
                    cache.dataDevice = DataDevice::CUDA;
                    cache.dataDeviceIds.clear();
                    cache.isKVCache = true;
                    cache.isPagedKVCache = true;
                    Data *firstLocal = nullptr;
                    for (auto &ref : plan.refs) {
                        int device = ref.first;
                        cache.dataDeviceIds.push_back(device);
                        Data *managerData = (Data*)ref.second;
                        Data *&local = cache.multiDeviceDatas[device];
                        if (local == nullptr) {
                            local = new Data(managerData->dataType);
                            local->SetKVCache();
                            local->cacheUid = cache.cacheUid;
                        }
                        restoreOne(*local, ref.second, queryManager(ref.second));
                        if (firstLocal == nullptr) {
                            firstLocal = local;
                        }
                    }
                    if (firstLocal == nullptr) {
                        return false;
                    }
                    cache.dataType = firstLocal->dataType;
                    cache.UpdateUnitSize();
                    cache.cudaData = nullptr;
                    cache.pageLen = firstLocal->pageLen;
                    cache.pageIndex = firstLocal->pageIndex;
                    cache.lastPageLen = firstLocal->lastPageLen;
                    cache.pagedKVCacheData = firstLocal->pagedKVCacheData;
                    cache.dims = firstLocal->dims;
                    return true;
                };

                bool restoredPrefix = false;
                if (restorePlanReady &&
                    model->RestorePagedPrefixCacheExtra(ctx, cachedLen)) {
                    restoredPrefix = true;
                    for (auto &plan : restorePlans) {
                        if (!applyRestorePlan(plan)) {
                            restoredPrefix = false;
                            break;
                        }
                    }
                }

                if (restoredPrefix) {
                    ctx->currentTokens.erase(
                        ctx->currentTokens.begin(),
                        ctx->currentTokens.begin() + cachedLen);
                    ctx->cacheLen = cachedLen;
#if defined(FASTLLM_DISK_PREFIX_CACHE)
                    model->OnPersistentPrefixRestored(ctx);
#endif
                } else {
                    // A prefix hit is useful only when its
                    // complete model state can be restored.
                    // Drop any model-specific partial state
                    // and let this request prefill normally.
                    for (auto &kv : ctx->pastKeyValues) {
                        ReleasePagedCachePages(kv.first, true);
                        ReleasePagedCachePages(kv.second, true);
                    }
                    ctx->cacheLen = 0;
                    ctx->intParams["paged_prefix_restore_disabled"] = 1;
                }
            }
        }
        return probeManager;
    }

    int basellm::RestorePDResidentPrefix(ResponseContext *context) {
        return RestorePDResidentPrefix(context, nullptr);
    }

    int basellm::RestorePDResidentPrefix(ResponseContext *context, int *fullMatch) {
        return RestorePDResidentPrefix(context, fullMatch, nullptr);
    }

    int basellm::RestorePDResidentPrefix(ResponseContext *context, int *fullMatch, PDResidentPrefixHints *hints) {
        RestoreResidentPrefixImpl(this, context, true, fullMatch, hints);
        return context->cacheLen;
    }

    int basellm::PreviewPDResidentPrefix(const std::vector<int> &tokens) {
        return PreviewPDResidentPrefix(tokens, -1);
    }

    int basellm::PreviewPDResidentPrefix(const std::vector<int> &tokens, int group) {
        if (!HasPDResidentPrefixCache() || tokens.empty()) return 0;
        const int groups = PDGroupCount();
        const auto devices = groups > 1 ? PDDevices() : std::vector<int>{};
        AssertInFastLLM(groups > 0 && group >= -1 && group < groups &&
            (groups == 1 || (!devices.empty() && devices.size() % groups == 0)), "Invalid PD cache probe group.");
        ResponseContext context;
        context.currentTokens = tokens;
        if (groups > 1) context.pastKeyValues.emplace_back();
        PrefillPrefixPreview preview;
        preview.Reset(tokens);
        int best = 0;
        // A DP group owns an independent cache. Every TP shard and the SWA
        // checkpoint of the same group must cover the reported prefix.
        const int first = group < 0 ? 0 : group;
        const int end = group < 0 ? groups : group + 1;
        for (int g = first; g < end; ++g) {
            if (groups > 1) {
                const auto width = devices.size() / groups;
                context.pastKeyValues.front().first.dataDeviceIds.assign(
                    devices.begin() + g * width, devices.begin() + (g + 1) * width);
            }
            ResidentPrefixManagers plan;
            plan.Init(this, &context);
            if (!plan.probe || plan.probe->pageLen <= 0) continue;
            const int page = plan.probe->pageLen;
            const auto &hashes = preview.Hashes(page);
            int pages = (tokens.size() - 1) / page;
            for (auto *manager : plan.managers) {
                pages = std::min(pages, manager->PreviewPrefix(hashes, preview.matches[manager]));
                if (pages * page <= best) break;
            }
            if (pages * page > best) {
                const int length = PreviewPagedPrefixCacheExtra(&context, pages * page, preview);
                best = std::max(best, std::min(pages * page, length) / page * page);
            }
        }
        return best;
    }

    static PagedCacheManager *RestoreResidentPrefix(basellm *model, ResponseContext *ctx) {
#ifdef USE_CUDA
        try {
#endif
            return RestoreResidentPrefixImpl(model, ctx);
#ifdef USE_CUDA
        } catch (const CudaWorkspaceExhausted &error) {
            // Prefix restoration runs before Forward's allocation guard. Keep
            // partial state owned by this failed request until normal removal;
            // no other request or rank may consume it in a forward.
            fprintf(stderr, "[Fastllm] Prefix restore failed: %s\n", error.what());
            ctx->isEnding = true;
            ctx->error = ResponseContextErrorPromptTooLong;
            model->NotifyResponseReady();
            return nullptr;
        }
#endif
    }

    static void RestoreDeferredHistory(basellm *model, ResponseContext *ctx) {
        // Rebuild image positions from the complete original prompt on replay.
        if (ctx->replayingKV && !ctx->multimodalInput.empty()) return;
        if (ctx->cacheLen == 0 &&
            ((model->ManagesPagedKVAdmission() && !model->IsPDDecode()) ||
             (ctx->multimodalInput.empty() && model->DeferHistoryCacheRestore())) &&
            !ctx->intParams.count("deferred_history_checked")) {
            ctx->intParams["deferred_history_checked"] = 1;
            if (ctx->multimodalInput.empty() ? model->TryRestoreRequestHistory(ctx) :
                                               model->TryRestoreMultimodalHistoryCache(ctx))
                model->OnResponseContextCreated(ctx);
        }
    }

    void basellm::NewMainLoop() {
        RunNewMainLoop(false);
    }

    void basellm::GPUMainLoop() {
        RunNewMainLoop(true);
    }

    void basellm::RunNewMainLoop(bool useGPUForward) {
        basellm *model = this;
        int maxTotalLens = 0;
        int totalPages = 0;
        int pagesLimit = 0; // 默认为totalPages的80%，Prefill不会让已用分页超过此限制
        int pageLen = fastllm::GetPageLen();

        int maxBatch = 512;
        if (model->maxBatch > 0) {
            maxBatch = model->maxBatch;
        }
        maxBatch = NormalizeMaxBatchByModelCapability(model, maxBatch);

        int prefillChunkSize = model->GetChunkedPrefillSize();
        int batchedPrefillTokenLimit = std::max(
            prefillChunkSize, model->GetBatchedPrefillTokenLimit());
        const bool boundedCacheUsesTokenGrowingStorage =
            useGPUForward && model->BoundedKVCacheUsesTokenGrowingStorage();
        // The first forward of an idle burst benefits from the model's full
        // prefill batch: it keeps the ragged kernels efficient.  Once decode
        // becomes active, however, repeatedly draining full prefill batches
        // can starve existing requests long enough for newly admitted requests
        // to form another large burst.  Use a smaller budget for those
        // add-prefills and yield one scheduler iteration to decode after each
        // such forward.  This is the non-mixed-forward equivalent of reserving
        // decode tokens in a continuous-batching token budget.
        int activePrefillTokenLimit = batchedPrefillTokenLimit;
        bool interleaveActivePrefill = false;
        if (useGPUForward && maxBatch > 1 && model->model_type == "qwen3_5") {
            activePrefillTokenLimit = std::min(batchedPrefillTokenLimit, 8192);
            interleaveActivePrefill = true;
        }
        if (const char *limitEnv =
                std::getenv("FASTLLM_ACTIVE_PREFILL_TOKEN_LIMIT")) {
            int configuredLimit = std::atoi(limitEnv);
            if (configuredLimit <= 0) {
                activePrefillTokenLimit = batchedPrefillTokenLimit;
                interleaveActivePrefill = false;
            } else {
                activePrefillTokenLimit = std::min(
                    batchedPrefillTokenLimit, configuredLimit);
                interleaveActivePrefill = true;
            }
        }

        // 辅助lambda：释放一个请求占用的所有KV Cache分页，并以allTokens重新初始化为pending prefill状态
        auto releaseAndReinitRequest = [&](ResponseContext *ctx) {
            model->ResetPersistentPrefixRestore(ctx);
            for (int i = 0; i < model->block_cnt; i++) {
                auto &kvFirst = ctx->pastKeyValues[i].first;
                auto &kvSecond = ctx->pastKeyValues[i].second;
                ReleasePagedCachePages(kvFirst, true);
                ReleasePagedCachePages(kvSecond, true);
            }
            ctx->currentTokens = ctx->allTokens;
            ctx->preTokens = 0;
            ctx->prefillRemain = (int)ctx->allTokens.size();
            ctx->cacheLen = 0;
            ctx->intParams.clear();
        };

        auto getPagedManagerFromCache = [](Data &cache) -> PagedCacheManager* {
            if (cache.multiDeviceData) {
                for (auto &it : cache.multiDeviceDatas) {
                    if (it.second != nullptr && it.second->pagedKVCacheData != nullptr) {
                        return it.second->pagedKVCacheData;
                    }
                }
            }
            return cache.pagedKVCacheData;
        };

        auto findRuntimePagedManager = [&]() -> PagedCacheManager* {
            if (model->kvCacheId >= 0) {
                for (auto &it : model->responseContextDict.dicts) {
                    ResponseContext *ctx = it.second;
                    if (ctx == nullptr || model->kvCacheId >= (int)ctx->pastKeyValues.size()) {
                        continue;
                    }
                    PagedCacheManager *manager =
                        getPagedManagerFromCache(ctx->pastKeyValues[model->kvCacheId].first);
                    if (manager != nullptr) {
                        return manager;
                    }
                }
            }
            return model->GetPagedKVCacheManager(model->kvCacheId, true);
        };

        // Attention layers allocate pages in lockstep.  Most decode steps are
        // not page-boundary steps, so probing one representative cache per
        // request avoids walking every layer and every TP-local cache just to
        // produce an empty page-needs map.
        std::function<int(Data&)> probeDecodePageNeed = [&](Data &cache) -> int {
            if (cache.multiDeviceData && !cache.multiDeviceDatas.empty()) {
                bool foundPagedLocal = false;
                for (auto &it : cache.multiDeviceDatas) {
                    if (it.second == nullptr) {
                        continue;
                    }
                    int localNeed = probeDecodePageNeed(*it.second);
                    if (localNeed > 0) {
                        return 1;
                    }
                    foundPagedLocal |= localNeed == 0;
                }
                if (foundPagedLocal) {
                    return 0;
                }
            }
            if (!cache.isPagedKVCache || cache.pagedKVCacheData == nullptr ||
                cache.pagedKVCacheData->type !=
                    PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE) {
                return -1;
            }
            return cache.pageIndex.empty() || cache.lastPageLen >= cache.pageLen;
        };

        auto collectDecodePageNeeds =
                [&](const std::vector<ResponseContext*> &contexts) -> std::map<PagedCacheManager*, int> {
            std::map<PagedCacheManager*, int> needs;
            if (model->kvMemConfig.enabled && !model->SupportsKvMemPrefixCache()) return needs;
            bool representativeCachesKnown = true;
            for (auto *ctx : contexts) {
                if (ctx == nullptr || model->kvCacheId < 0 ||
                    model->kvCacheId >= (int)ctx->pastKeyValues.size()) {
                    representativeCachesKnown = false;
                    break;
                }
                int need = probeDecodePageNeed(
                    ctx->pastKeyValues[model->kvCacheId].first);
                if (need > 0) {
                    representativeCachesKnown = false;
                    break;
                }
                if (need < 0) {
                    representativeCachesKnown = false;
                    break;
                }
            }
            if (representativeCachesKnown) {
                return needs;
            }
            std::function<void(Data&)> addCacheNeed = [&](Data &cache) {
                if (cache.multiDeviceData && !cache.multiDeviceDatas.empty()) {
                    bool usedLocal = false;
                    for (auto &it : cache.multiDeviceDatas) {
                        if (it.second != nullptr) {
                            addCacheNeed(*it.second);
                            usedLocal = true;
                        }
                    }
                    if (usedLocal) {
                        return;
                    }
                }
                if (!cache.isPagedKVCache || cache.pagedKVCacheData == nullptr) {
                    return;
                }
                if (cache.pagedKVCacheData->type != PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE) {
                    return;
                }
                if (cache.pageIndex.empty() || cache.lastPageLen >= cache.pageLen) {
                    needs[cache.pagedKVCacheData]++;
                }
            };
            for (auto *ctx : contexts) {
                if (ctx == nullptr) {
                    continue;
                }
                for (int i = 0; i < model->block_cnt && i < (int)ctx->pastKeyValues.size(); i++) {
                    addCacheNeed(ctx->pastKeyValues[i].first);
                    addCacheNeed(ctx->pastKeyValues[i].second);
                }
            }
            return needs;
        };

        auto hasPagedManagerShortage = [](const std::map<PagedCacheManager*, int> &needs) -> bool {
            for (auto &it : needs) {
                PagedCacheManager *manager = it.first;
                if (manager == nullptr || it.second <= 0) {
                    continue;
                }
                int freePages = 0;
                {
                    std::lock_guard<std::mutex> guard(manager->pageIndexLocker);
                    freePages = manager->FreePageCount();
                }
                if (freePages < it.second) {
                    return true;
                }
            }
            return false;
        };

        struct PageNeedState {
            std::map<PagedCacheManager*, int> needs;
            bool impossible = false;
        };

        auto mergePageNeeds = [](std::map<PagedCacheManager*, int> &dst,
                                 const std::map<PagedCacheManager*, int> &src) {
            for (auto &it : src) {
                if (it.first != nullptr && it.second > 0) {
                    dst[it.first] += it.second;
                }
            }
        };

        auto addManagerPageNeed = [&](PagedCacheManager *manager, int currentTokens,
                                      int currentPages, int appendTokens,
                                      int retainedTokens, PageNeedState &state) {
            if (manager == nullptr || appendTokens <= 0 ||
                manager->type != PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE ||
                manager->pageLen <= 0) {
                return;
            }
            currentTokens = std::max(0, currentTokens);
            currentPages = std::max(0, currentPages);
            long long totalTokens = (long long)currentTokens + appendTokens;
            if (retainedTokens >= 0 && prefillChunkSize > 0) {
                // Bounded (for example sliding-window) caches are compacted
                // after every prefill chunk.  Reserving the whole prompt here
                // incorrectly rejects any prompt longer than their small
                // per-layer pool even though those pages are reused by later
                // chunks.  Include one partial retained page because trimming
                // releases only complete pages.
                long long peakTokens = (long long)retainedTokens +
                                       prefillChunkSize + manager->pageLen - 1;
                totalTokens = std::min(totalTokens, peakTokens);
            }
            int totalPages = (totalTokens + manager->pageLen - 1) / manager->pageLen;
            if (totalPages > manager->maxPages) {
                state.impossible = true;
                return;
            }
            int newPages = totalPages - currentPages;
            if (newPages > 0) {
                state.needs[manager] += newPages;
            }
        };

        auto collectPrefillPageNeeds = [&](ResponseContext *ctx, int appendTokens) -> PageNeedState {
            PageNeedState state;
            if (model->kvMemConfig.enabled && !model->SupportsKvMemPrefixCache()) return state;
            if (ctx == nullptr || appendTokens <= 0) {
                return state;
            }

            std::function<bool(Data&, int, int, PageNeedState&)> addExistingCacheNeed =
                    [&](Data &cache, int tokens, int retainedTokens,
                        PageNeedState &out) -> bool {
                if (cache.multiDeviceData && !cache.multiDeviceDatas.empty()) {
                    bool usedLocal = false;
                    for (auto &it : cache.multiDeviceDatas) {
                        if (it.second != nullptr) {
                            usedLocal = addExistingCacheNeed(
                                *it.second, tokens, retainedTokens, out) || usedLocal;
                        }
                    }
                    if (usedLocal) {
                        return true;
                    }
                }
                if (!cache.isPagedKVCache || cache.pagedKVCacheData == nullptr) {
                    return false;
                }
                int currentPages = (int)cache.pageIndex.size();
                int cachePageLen = cache.pageLen > 0 ? cache.pageLen : cache.pagedKVCacheData->pageLen;
                int currentTokens = currentPages > 0 ?
                        (currentPages - 1) * cachePageLen + cache.lastPageLen : 0;
                addManagerPageNeed(cache.pagedKVCacheData, currentTokens,
                                   currentPages, tokens, retainedTokens, out);
                return true;
            };

            for (int li = 0; li < model->block_cnt && li < (int)ctx->pastKeyValues.size(); li++) {
                int retainedTokens = model->GetKVCacheRetainedTokens(li);
                if (retainedTokens >= 0 && boundedCacheUsesTokenGrowingStorage) {
                    retainedTokens = -1;
                }
                for (int keyFlag = 0; keyFlag < 2; keyFlag++) {
                    bool isKey = keyFlag == 0;
                    Data &cache = isKey ? ctx->pastKeyValues[li].first : ctx->pastKeyValues[li].second;
                    if (addExistingCacheNeed(cache, appendTokens,
                                             retainedTokens, state)) {
                        continue;
                    }
                    auto refs = model->GetPagedKVCacheManagersForRequest(li, isKey, ctx);
                    for (auto &ref : refs) {
                        addManagerPageNeed(ref.second, 0, 0, appendTokens,
                                           retainedTokens, state);
                    }
                }
            }
            return state;
        };

        auto *pcm = model->GetPagedKVCacheManager(model->kvCacheId, true);
        if (model->kvMemConfig.enabled) {
            maxTotalLens = model->SupportsKvMemBatch() ? model->tokensLimit : model->kvMemConfig.maxTokens;
            if (!model->SupportsKvMemBatch()) maxBatch = 1;
        } else if (pcm != nullptr) {
            totalPages = pcm->maxPages;
            pageLen = pcm->pageLen;
            maxTotalLens = totalPages * pageLen;
            pagesLimit = totalPages * 4 / 5;
            maxBatch = std::max(1, std::min(maxBatch, maxTotalLens / 128));
            model->tokensLimit = maxTotalLens;
            model->promptLimit = pagesLimit * pageLen;
            if (model->verbose) {
                printf("Fastllm KV Cache Token limit: %d tokens (totalPages=%d, pageLen=%d).\n", maxTotalLens, totalPages, pageLen);
                printf("Fastllm AddPrefill Pages limit: %d pages (80%% of %d).\n", pagesLimit, totalPages);
                printf("Fastllm Batch limit: %d.\n", maxBatch);
            }
        } else if (model->tokensLimit > 0) {
            maxTotalLens = model->tokensLimit;
            totalPages = std::max(1, maxTotalLens / pageLen);
            pagesLimit = model->promptLimit > 0 ?
                std::max(1, (model->promptLimit + pageLen - 1) / pageLen) :
                totalPages * 4 / 5;
            maxBatch = std::max(1, std::min(maxBatch, maxTotalLens / 128));
            if (model->promptLimit <= 0) {
                model->promptLimit = pagesLimit * pageLen;
            }
            if (model->verbose) {
                printf("Fastllm KV Cache Token limit: %d tokens (pageLen=%d).\n", maxTotalLens, pageLen);
                printf("Fastllm AddPrefill Pages limit: %d pages.\n", pagesLimit);
                printf("Fastllm Batch limit: %d.\n", maxBatch);
            }
        }

        auto lastRecordTime = std::chrono::system_clock::now();
        long long genTokens = 0;
        const bool canUseFastDecodeInput =
            model->model_type == "qwen3" || model->model_type == "qwen3_5";
        const bool printProfile = GetFastllmEnv().printProfile;
        int idlePrefillBatchWaitUs =
            useGPUForward && maxBatch > 1 && model->model_type == "qwen3_5" ?
            50000 : 0;
        int idlePrefillBatchQuietUs = idlePrefillBatchWaitUs > 0 ? 20000 : 0;
        if (useGPUForward && maxBatch > 1) {
            const char *waitEnv = std::getenv("FASTLLM_IDLE_PREFILL_BATCH_WAIT_US");
            if (waitEnv != nullptr) {
                idlePrefillBatchWaitUs = std::max(0, std::atoi(waitEnv));
            }
            const char *quietEnv = std::getenv("FASTLLM_IDLE_PREFILL_BATCH_QUIET_US");
            if (quietEnv != nullptr) {
                idlePrefillBatchQuietUs = std::max(0, std::atoi(quietEnv));
            }
            idlePrefillBatchQuietUs = std::min(idlePrefillBatchQuietUs,
                                               idlePrefillBatchWaitUs);
        }
        std::chrono::steady_clock::time_point idlePrefillBatchDeadline;
        std::chrono::steady_clock::time_point idlePrefillBatchHardDeadline;
        size_t idlePrefillBatchObservedSize = 0;
        bool activePrefillNeedsDecode = false;
        std::set<int> idleBurstPrefillHandles;
        if (model->verbose && interleaveActivePrefill) {
            printf("Fastllm Active AddPrefill token limit: %d "
                   "(full idle burst, decode interleave enabled).\n",
                   activePrefillTokenLimit);
        }
        LastTokensManager tokensManager;
        tokensManager.units.reserve(std::max(1, maxBatch));
        while (true) {
            std::vector <Data*> attentionMasks;
            std::vector <Data*> positionIds;
            std::vector <Data*> ownedAttentionMasks;
            std::vector <Data*> ownedPositionIds;
            std::vector <std::pair <Data*, Data*> > pastKeyValues;
            std::vector <float> ids;
            std::vector <int> seqLens;
            std::vector <int> handles;
            std::vector <GenerationConfig> generationConfigs;
            std::vector <ResponseContext*> tokenContexts;
            std::vector <std::vector <float>* > logits;
            std::vector <float> decodePositionValues;
            std::vector <Data> decodePositionIds;
            static const std::vector<int> decodeScalarDims = {1, 1};
            const int reserveBatch = std::max(1, maxBatch);
            bool selectedNeedLastTokens = false;
            bool selectedHasPrompt = false;
            bool selectedHasDecode = false;
            attentionMasks.reserve(reserveBatch);
            positionIds.reserve(reserveBatch);
            ownedAttentionMasks.reserve(reserveBatch);
            ownedPositionIds.reserve(reserveBatch);
            pastKeyValues.reserve(reserveBatch * model->block_cnt);
            ids.reserve(reserveBatch);
            seqLens.reserve(reserveBatch);
            handles.reserve(reserveBatch);
            generationConfigs.reserve(reserveBatch);
            tokenContexts.reserve(reserveBatch);
            logits.reserve(reserveBatch);
            decodePositionValues.reserve(reserveBatch);
            decodePositionIds.reserve(reserveBatch);

            RequestDiagnosticBatchOperation diagnosticDictWait(RequestDiagnosticHandlesForModel(model),
                "scheduler_dict_lock_wait", RequestDiagnosticResource("model.dictLocker", &model->dictLocker).c_str());
            std::unique_lock<std::mutex> dictLocker(model->dictLocker);
            diagnosticDictWait.Finish();
            RequestDiagnosticBatchOperation diagnosticSelect(RequestDiagnosticHandlesForModel(model),
                "scheduler_select", RequestDiagnosticResource("model.dictLocker", &model->dictLocker).c_str());
            // Pair the shutdown check with the condition variable's lock so
            // its notification cannot be lost before an idle wait.
            if (model->isFree) break;
            const bool pendingReceivers = model->ReapPDReceivers();
            if (model->RunDecodePipeline(dictLocker, maxBatch, maxTotalLens, &genTokens, &lastRecordTime)) continue;
            auto &forwardLocker = model->forwardLocker;

            model->FlushPDAnnouncements();
            // 单次遍历：处理abort、释放isEnding的KV cache、统计alive、构建orders、检测hasPrefill
            std::vector <int> abortHandles;
            int busyPages = 0, currentActivate = 0;
            bool hasPrefill = false;
            bool pendingPD = false;
            struct DecodeOrder {
                int sortKey;
                int handle;
                ResponseContext *context;
            };
            std::vector <DecodeOrder> orders;
            orders.reserve(model->responseContextDict.dicts.size());
            int limit = (maxTotalLens > 0) ? maxTotalLens : 999999999;

            for (auto &it: model->responseContextDict.dicts) {
                if (it.second->isAbort) {
                    // Do not publish an aborted prefix here. This loop runs with
                    // dictLocker held on the scheduler thread; for long contexts the
                    // synchronous record/publish blocks every API thread and makes
                    // later requests look permanently queued. Dropping the partial
                    // prefix only costs one future cache miss.
                    abortHandles.push_back(it.first);
                    continue;
                }
                if (it.second->isEnding) {
                    it.second->pdPending.reset();
                    model->OnResponseContextFinished(it.second);
                    for (int i = 0; i < model->block_cnt; i++) {
                        auto &kvFirst = it.second->pastKeyValues[i].first;
                        auto &kvSecond = it.second->pastKeyValues[i].second;
                        ReleasePagedCachePages(kvFirst);
                        ReleasePagedCachePages(kvSecond);
                    }
                    continue;
                }
                if (!model->PollPendingPD(it.second, maxTotalLens)) {
                    pendingPD |= bool(it.second->pdPending);
                    continue;
                }
                if (it.second->preTokens > 0 && !it.second->NeedsPrefill()) {
                    currentActivate++;
                }
                if (it.second->preTokens == 0) {
                    hasPrefill = true;
                }
                orders.push_back({-(int)it.second->currentTokens.size(), it.first, it.second});
            }
            for (auto &it : abortHandles) {
                model->RemoveResponseContext(it);
            }
            sort(orders.begin(), orders.end(), [](const DecodeOrder &a, const DecodeOrder &b) {
                if (a.sortKey != b.sortKey) {
                    return a.sortKey < b.sortKey;
                }
                return a.handle < b.handle;
            });

            if (currentActivate == 0) {
                activePrefillNeedsDecode = false;
                if (!hasPrefill) {
                    idleBurstPrefillHandles.clear();
                }
            }

            // When the GPU is completely idle, the first HTTP request can wake
            // this loop and take dictLocker before the sibling requests in the
            // same burst have registered.  That turns one uniform batched
            // prefill into a small prefill followed by a second large prefill.
            // Give only the idle/no-active case a short, bounded collection
            // window.  HTTP request preparation can span several milliseconds,
            // so finish after a short quiet period instead of measuring only
            // from the first request.  The hard deadline bounds single-request
            // latency even when requests keep trickling in.  Once decode has
            // started we never delay an iteration.
            if (idlePrefillBatchWaitUs > 0 && currentActivate == 0 && hasPrefill &&
                (int)orders.size() < maxBatch) {
                auto now = std::chrono::steady_clock::now();
                if (idlePrefillBatchHardDeadline == std::chrono::steady_clock::time_point()) {
                    idlePrefillBatchHardDeadline =
                        now + std::chrono::microseconds(idlePrefillBatchWaitUs);
                    idlePrefillBatchObservedSize = orders.size();
                    idlePrefillBatchDeadline = std::min(
                        idlePrefillBatchHardDeadline,
                        now + std::chrono::microseconds(idlePrefillBatchQuietUs));
                } else if (orders.size() > idlePrefillBatchObservedSize) {
                    idlePrefillBatchObservedSize = orders.size();
                    idlePrefillBatchDeadline = std::min(
                        idlePrefillBatchHardDeadline,
                        now + std::chrono::microseconds(idlePrefillBatchQuietUs));
                }
                if (now < idlePrefillBatchDeadline) {
                    diagnosticSelect.Finish();
                    RequestDiagnosticBatchOperation diagnosticWait(RequestDiagnosticHandlesForModel(model),
                        "scheduler_batch_collection_wait", "model.dictCV");
                    model->dictCV.wait_until(dictLocker, idlePrefillBatchDeadline);
                    continue;
                }
            }
            idlePrefillBatchDeadline = std::chrono::steady_clock::time_point();
            idlePrefillBatchHardDeadline = std::chrono::steady_clock::time_point();
            idlePrefillBatchObservedSize = 0;
            // Keep the whole burst collected while idle on the efficient full
            // prefill budget. Without remembering burst membership, the
            // second through last groups of that burst are indistinguishable
            // from latency-sensitive add-prefills once its first group starts
            // decoding.
            if (interleaveActivePrefill && currentActivate == 0 && hasPrefill) {
                idleBurstPrefillHandles.clear();
                for (auto &order : orders) {
                    if (order.context->preTokens == 0) {
                        idleBurstPrefillHandles.insert(order.handle);
                    }
                }
            } else if (!idleBurstPrefillHandles.empty()) {
                for (auto it = idleBurstPrefillHandles.begin();
                     it != idleBurstPrefillHandles.end();) {
                    auto contextIt = model->responseContextDict.dicts.find(*it);
                    if (contextIt == model->responseContextDict.dicts.end() ||
                        contextIt->second->isAbort ||
                        contextIt->second->isEnding ||
                        contextIt->second->preTokens != 0) {
                        it = idleBurstPrefillHandles.erase(it);
                    } else {
                        ++it;
                    }
                }
            }

            // 通过PagedCacheManager获取实际使用的物理页数（复用的页只算一次）
            if (totalPages > 0) {
                PagedCacheManager *probeManager = findRuntimePagedManager();
                if (probeManager != nullptr) {
                    std::lock_guard<std::mutex> guard(probeManager->pageIndexLocker);
                    busyPages = probeManager->maxPages - probeManager->FreePageCount();
                    totalPages = probeManager->maxPages;
                    pageLen = probeManager->pageLen;
                    maxTotalLens = totalPages * pageLen;
                    pagesLimit = totalPages * 4 / 5;
                }
            }

            // 当busyPages未超过pagesLimit时可以开启新的Prefill；超过时只做Decode
            bool canAddPrefill = (pagesLimit > 0) ? (busyPages < pagesLimit) : true;
            int activeBeforeSelection = currentActivate;
            bool isActiveAddPrefill = interleaveActivePrefill &&
                hasPrefill &&
                activeBeforeSelection > 0;
            bool forceDecodeThisIteration = activeBeforeSelection > 0 &&
                isActiveAddPrefill && activePrefillNeedsDecode;
            bool hasIdleBurstPrefill = !idleBurstPrefillHandles.empty();
            int currentPrefillTokenLimit =
                isActiveAddPrefill && !hasIdleBurstPrefill ?
                activePrefillTokenLimit : batchedPrefillTokenLimit;

            for (int isPrompt = 1; isPrompt >= 0; isPrompt--) {
                if (isPrompt == 1 && forceDecodeThisIteration) {
                    continue;
                }
                if (isPrompt == 0 && seqLens.size() > 0) {
                    continue;
                }
                // 超过阈值时跳过Prefill
                if (isPrompt == 1 && !canAddPrefill) {
                    continue;
                }
                // 未超过阈值且有pending的prefill请求时，优先尝试prefill；但如果prefill阶段没收集到任何请求，回退做decode
                if (isPrompt == 0 && hasPrefill && canAddPrefill &&
                    seqLens.size() > 0) {
                    continue;
                }

                int prefillTokenCount = 0;
                int curBusyPages = busyPages;
                int pendingNewPages = 0;
                bool selectedMultimodal = false;
                std::map<PagedCacheManager*, int> selectedPrefillPageNeeds;

                for (auto &ii : orders) {
                    ResponseContext *ctx = ii.context;

                    if (ctx->isEnding) {
                        continue;
                    }
                    if (isPrompt && ctx->preTokens != 0) {
                        continue;
                    }
                    if (!isPrompt && ctx->preTokens == 0) {
                        continue;
                    }
                    if (!isPrompt && !CanBatchUnchunkedInput(seqLens, ctx->currentTokens.size(), prefillChunkSize)) {
                        continue;
                    }

                    bool isMultimodal = !ctx->multimodalInput.empty();
                    if (selectedMultimodal && !isMultimodal) {
                        continue;
                    }
                    if (isMultimodal && seqLens.size() > 0) {
                        continue;
                    }

                    int contextTokens = isPrompt ? ctx->cacheLen + (int)ctx->currentTokens.size() :
                                                    (int)ctx->allTokens.size();
                    if ((maxTotalLens > 0 && contextTokens > maxTotalLens) ||
                        contextTokens > model->max_positions) {
                        ctx->isEnding = true;
                        ctx->error = ResponseContextErrorPromptTooLong;
                        // printf("[Handle %d] Finished. Reason: prompt too long (cacheLen=%d, currentTokens=%d, maxTotalLens=%d, max_positions=%d).\n",
                               // it.first, it.second->cacheLen, (int)it.second->currentTokens.size(), maxTotalLens, model->max_positions);
                        continue;
                    }
                    if (!isPrompt && maxTotalLens > 0 && contextTokens >= maxTotalLens) {
                        ctx->isEnding = true;
                        ctx->TryRecordPagedCache(model);
                        continue;
                    }

                    if (isPrompt) {
#if defined(FASTLLM_DISK_PREFIX_CACHE)
                        // kvMemConfig owns KV management exclusively and never uses the
                        // paged/persistent prefix cache (same gate as qwen3_5.cpp).
                        if (!model->kvMemConfig.enabled) {
                            model->PreparePersistentPrefixCache(ctx);
                            if (model->PersistentPrefixRestorePending(ctx)) continue;
                        }
#endif
                        if (!model->CanAdmitResponseContext(ctx)) continue;
                        if (auto *manager = RestoreResidentPrefix(model, ctx)) {
                            std::lock_guard<std::mutex> guard(manager->pageIndexLocker);
                            curBusyPages = manager->maxPages - manager->FreePageCount() + pendingNewPages;
                        }
                        if (ctx->isEnding) continue;

                        // currentActivate already includes every pending
                        // prefill selected earlier in this pass.  Adding
                        // seqLens.size() again halves the usable capacity on
                        // every pass (32 -> 16 -> 8 -> 4 ...).
                        if (currentActivate >= maxBatch) {
                            continue;
                        }

                        RestoreDeferredHistory(model, ctx);

                        int thisLen = (int)ctx->currentTokens.size();
                        int thisPages = (thisLen + pageLen - 1) / pageLen;

                        PageNeedState pageNeed = collectPrefillPageNeeds(ctx, thisLen);
                        if (pageNeed.impossible) {
                            ctx->isEnding = true;
                            ctx->error = ResponseContextErrorPromptTooLong;
                            continue;
                        }
                        std::map<PagedCacheManager*, int> combinedPrefillPageNeeds = selectedPrefillPageNeeds;
                        mergePageNeeds(combinedPrefillPageNeeds, pageNeed.needs);
                        if (hasPagedManagerShortage(combinedPrefillPageNeeds)) {
                            continue;
                        }

                        // Prefill后已用分页不能超过pagesLimit（除非单个请求就超过了）
                        if (pagesLimit > 0 && curBusyPages + thisPages > pagesLimit) {
                            bool noActiveRequests = currentActivate == 0 && seqLens.empty();
                            // pagesLimit is a soft prefill throttle. Do not let cached or
                            // stale page accounting leave pending requests unscheduled forever.
                            if (!noActiveRequests) {
                                if (seqLens.size() > 0 || thisPages <= pagesLimit) {
                                    continue;
                                }
                                if (currentActivate > 0) {
                                    continue;
                                }
                            }
                        }

                        if (thisLen > prefillChunkSize) {
                            if (seqLens.size() > 0) {
                                continue;
                            }
                        } else {
                            if (prefillTokenCount + thisLen > currentPrefillTokenLimit && seqLens.size() > 0) {
                                continue;
                            }
                        }
                        if (!model->TryAdmitResponseContext(ctx)) continue;
                        prefillTokenCount += thisLen;
                        curBusyPages += thisPages;
                        pendingNewPages += thisPages;
                        selectedPrefillPageNeeds.swap(combinedPrefillPageNeeds);
                        currentActivate++;
                    } else if (ctx->NeedsPrefill()) {
                        // A restored suffix can use decode kernels on its first
                        // forward. Its cached tokens do not reserve a request slot.
                        if (currentActivate >= maxBatch || !model->CanAdmitResponseContext(ctx) ||
                            !model->TryAdmitResponseContext(ctx)) continue;
                        ++currentActivate;
                    }

                    generationConfigs.push_back(ctx->generationConfig);
                    model->PrepareToolCallConstraint(ctx, generationConfigs.back());
                    bool ctxNeedRepeatPenalty = generationConfigs.back().NeedsTokenHistory();
                    selectedNeedLastTokens |= ctxNeedRepeatPenalty ||
                                              (generationConfigs.back().output_logits &&
                                               !generationConfigs.back().IsSimpleGreedy()) ||
                                              !generationConfigs.back().tool_call_allowed_token_ids.empty();
                    logits.push_back(CreatePendingResultLogits(ctx->generationConfig));

                    tokenContexts.push_back(ctx);
                    handles.push_back(ii.handle);
                    selectedHasPrompt |= isPrompt != 0;
                    selectedHasDecode |= isPrompt == 0;
                    if (isMultimodal) {
                        selectedMultimodal = true;
                    }

                    bool fastDecodeInput = canUseFastDecodeInput && !isPrompt && !isMultimodal && ctx->currentTokens.size() == 1;
                    if (fastDecodeInput) {
                        ids.push_back((float)ctx->currentTokens[0]);
                        seqLens.push_back(1);
                        attentionMasks.push_back(nullptr);

                        float position = ctx->allTokens.empty() ? 0.0f : (float)(ctx->allTokens.size() - 1);
                        decodePositionValues.push_back(position);
                        decodePositionIds.emplace_back(DataType::FLOAT32, decodeScalarDims,
                                                       DataDevice::CPU, (void*)&decodePositionValues.back());
                        positionIds.push_back(&decodePositionIds.back());
                        ctx->preTokens += 1;
                    } else {
                        if (ctx->preTokens == 0) {
                            ctx->intParams["add_special_tokens"] = ctx->cacheLen > 0 ? false : ctx->generationConfig.add_special_tokens;
                            ctx->intParams["promptLen"] = ctx->cacheLen + ctx->currentTokens.size();
                            ctx->intParams["index"] = 0;
                        } else {
                            ctx->intParams["index"]++;
                        }
                        Data inputIds, attentionMask, curPositionIds;
                        std::vector<std::vector<float> > tokens;
                        tokens.resize(1);
                        tokens[0].reserve(ctx->currentTokens.size());
                        for (int i: ctx->currentTokens) {
                            tokens[0].push_back(i);
                        }
                        model->FillLLMInputs(tokens, ctx->intParams, inputIds, attentionMask, curPositionIds);
                        ToDataType(attentionMask, model->dataType);

                        seqLens.push_back(inputIds.Count(0));
                        for (int i = 0; i < inputIds.Count(0); i++) {
                            ids.push_back(((float *) inputIds.cpuData)[i]);
                        }
                        if (attentionMask.dims.size() == 0) {
                            attentionMasks.push_back(nullptr);
                        } else {
                            attentionMasks.push_back(new Data());
                            ownedAttentionMasks.push_back(attentionMasks.back());
                            attentionMask.ToDevice(DataDevice::CPU);
                            attentionMasks.back()->CopyFrom(attentionMask);
                        }
                        if (curPositionIds.dims.size() == 0) {
                            positionIds.push_back(nullptr);
                        } else {
                            positionIds.push_back(new Data());
                            ownedPositionIds.push_back(positionIds.back());
                            positionIds.back()->CopyFrom(curPositionIds);
                        }
                        ctx->preTokens += seqLens.back();
                    }
                    for (int i = 0; i < model->block_cnt; i++) {
                        pastKeyValues.push_back(std::make_pair(&ctx->pastKeyValues[i].first,
                                                               &ctx->pastKeyValues[i].second));
                    }

                    if (selectedMultimodal) {
                        break;
                    }
                    if (seqLens.size() >= maxBatch || (totalPages > 0 && curBusyPages >= totalPages)) {
                        break;
                    }
                }
            }

            if (!seqLens.empty()) {
                if (selectedHasPrompt && interleaveActivePrefill) {
                    // If an idle burst did not fit in its first full-sized
                    // forward, let the newly active requests decode before
                    // admitting the remainder.  Burst membership decides
                    // whether that remainder retains the full prefill budget.
                    activePrefillNeedsDecode =
                        isActiveAddPrefill ||
                        (activeBeforeSelection == 0 &&
                         handles.size() < orders.size());
                } else if (selectedHasDecode) {
                    activePrefillNeedsDecode = false;
                }
            }

            if (selectedNeedLastTokens) {
                tokensManager.units.resize(tokenContexts.size());
                for (size_t row = 0; row < tokenContexts.size(); ++row) {
                    SetSamplingHistory(tokensManager, row, generationConfigs[row], tokenContexts[row]->tokens);
                }
            } else {
                // Keep the existing empty-history fast path for GPU sampling.
                tokensManager.units.clear();
            }

            // Decode阶段：检查空闲分页是否足够，不够时释放资源
            if (seqLens.size() > 0 && selectedHasDecode) {
                auto pageNeeds = collectDecodePageNeeds(tokenContexts);
                if (!pageNeeds.empty()) {
                    while (hasPagedManagerShortage(pageNeeds)) {
                        // 空闲分页不够，从本轮decode批次中选择上下文最长的请求驱逐
                        int maxLen = -1, evictIdx = -1;
                        std::function<int(const Data&)> getCacheLen =
                                [&](const Data &cache) -> int {
                            int len = 0;
                            if (cache.multiDeviceData && !cache.multiDeviceDatas.empty()) {
                                for (auto &it : cache.multiDeviceDatas) {
                                    if (it.second != nullptr) {
                                        len = std::max(len, getCacheLen(*it.second));
                                    }
                                }
                                if (len > 0) {
                                    return len;
                                }
                            }
                            if (cache.isPagedKVCache && !cache.pageIndex.empty()) {
                                return ((int)cache.pageIndex.size() - 1) * cache.pageLen +
                                       cache.lastPageLen;
                            }
                            if (cache.expansionDims.size() > 1) {
                                return cache.expansionDims[1];
                            }
                            return cache.dims.size() > 1 ? cache.dims[1] : 0;
                        };
                        for (int i = 0; i < (int)handles.size(); i++) {
                            auto &ctx = *tokenContexts[i];
                            auto &kvFirst = ctx.pastKeyValues[model->kvCacheId].first;
                            int curLen = getCacheLen(kvFirst);
                            if (curLen > 0) {
                                if (curLen > maxLen) {
                                    maxLen = curLen;
                                    evictIdx = i;
                                }
                            }
                        }
                        if (evictIdx == -1) {
                            break;
                        }
                        int evictHandle = handles[evictIdx];
                        auto *evictCtx = model->responseContextDict.dicts[evictHandle];
                        int evictedPages = (int)evictCtx->pastKeyValues[model->kvCacheId].first.pageIndex.size();
                        // printf("[Handle %d] Evicting for recompute: releasing %d pages (contextLen=%d).\n", evictHandle, evictedPages, maxLen);
                        releaseAndReinitRequest(evictCtx);

                        // 从本轮decode批次中移除被驱逐的请求
                        handles.erase(handles.begin() + evictIdx);
                        tokenContexts.erase(tokenContexts.begin() + evictIdx);
                        seqLens.erase(seqLens.begin() + evictIdx);
                        generationConfigs.erase(generationConfigs.begin() + evictIdx);
                        if (!tokensManager.units.empty()) {
                            tokensManager.units.erase(tokensManager.units.begin() + evictIdx);
                        }
                        if (logits[evictIdx] != nullptr) {
                            delete logits[evictIdx];
                        }
                        logits.erase(logits.begin() + evictIdx);
                        attentionMasks.erase(attentionMasks.begin() + evictIdx);
                        positionIds.erase(positionIds.begin() + evictIdx);
                        pastKeyValues.erase(pastKeyValues.begin() + evictIdx * model->block_cnt,
                                            pastKeyValues.begin() + (evictIdx + 1) * model->block_cnt);

                        // 重新统计所有层 K/V manager 的需求。CUDA graph 会在进入
                        // forward 前为所有层预分配 page，单看代表层不够。
                        pageNeeds = collectDecodePageNeeds(tokenContexts);
                    }
                    if (!pageNeeds.empty() && !hasPagedManagerShortage(pageNeeds)) {
                        // 重新计算ids
                        ids.clear();
                        for (int i = 0; i < (int)tokenContexts.size(); i++) {
                            auto &ctx = *tokenContexts[i];
                            for (int t : ctx.currentTokens) {
                                ids.push_back((float)t);
                            }
                        }
                    } else if (hasPagedManagerShortage(pageNeeds)) {
                        for (auto *ctx : tokenContexts) {
                            if (ctx != nullptr) {
                                releaseAndReinitRequest(ctx);
                            }
                        }
                        handles.clear();
                        tokenContexts.clear();
                        seqLens.clear();
                        generationConfigs.clear();
                        if (!tokensManager.units.empty()) {
                            tokensManager.units.clear();
                        }
                        ReleasePendingResultLogits(logits);
                        logits.clear();
                        attentionMasks.clear();
                        positionIds.clear();
                        pastKeyValues.clear();
                        ids.clear();
                    }
                }
                if (handles.empty()) {
                    seqLens.clear();
                }
            }

            if (seqLens.size() > 0) {
                ResponseContext *singleContext = nullptr;
                bool isSingleMultimodal = false;
                if (handles.size() == 1) {
                    auto contextIt = model->responseContextDict.dicts.find(handles[0]);
                    if (contextIt != model->responseContextDict.dicts.end()) {
                        singleContext = contextIt->second;
                        isSingleMultimodal = !singleContext->multimodalInput.empty();
                    }
                }
                diagnosticSelect.Finish();
                dictLocker.unlock();
                RequestDiagnosticBatchOperation diagnosticForwardWait(handles, "forward_lock_wait",
                    RequestDiagnosticResource("model.forwardLocker", &forwardLocker).c_str());
                forwardLocker.lock();
                CheckpointTrace("forward_lock_acquired");
                diagnosticForwardWait.Finish();
                RequestDiagnosticBatchOperation diagnosticForward(handles, "native_forward",
                    RequestDiagnosticResource("model.forwardLocker", &forwardLocker).c_str());
#ifdef USE_CUDA
                // FastllmCudaClearBigBuffer();
#endif
                Data inputIds = Data(DataType::FLOAT32, {1, (int) ids.size()}, ids);
                std::vector<int> ret;
                int chunkedPrefillToken = -1;
                const uint64_t nativeStepBeginNs = GetFastllmObservabilityMode() == FastllmObservabilityMode::Off ? 0 : FastllmObservationTimestampNs();
                const uint64_t nativeVisionBeforeNs = singleContext ? singleContext->nativeGeneration.visionElapsedNs : 0;
                std::chrono::system_clock::time_point profileStartTime;
                if (printProfile) {
                    profileStartTime = std::chrono::system_clock::now();
                    ClearProfiler();
                }
                if (isSingleMultimodal) {
                    ret = model->ForwardMultimodalContext(
                        singleContext,
                        inputIds,
                        attentionMasks[0] == nullptr ? Data() : *attentionMasks[0],
                        positionIds[0] == nullptr ? Data() : *positionIds[0],
                        generationConfigs[0],
                        tokensManager,
                        &logits
                    );
                } else if (!model->kvMemConfig.enabled &&
                           singleContext != nullptr && seqLens.size() == 1 &&
                           seqLens[0] > prefillChunkSize &&
                           model->TryForwardChunkedPrefill(
                               inputIds, attentionMasks[0] == nullptr ? Data() : *attentionMasks[0],
                               positionIds[0] == nullptr ? Data() : *positionIds[0],
                               singleContext->pastKeyValues, generationConfigs[0],
                               tokensManager, logits[0], chunkedPrefillToken)) {
                    ret = {chunkedPrefillToken};
                } else if (seqLens.size() == 1 && (seqLens[0] > prefillChunkSize ||
                           (model->kvMemConfig.enabled && !model->SupportsKvMemBatch() && seqLens[0] > 1))) {
                    int len = seqLens[0];
                    std::vector <std::pair <Data, Data> > *pastKeyValue1;
                    dictLocker.lock();
                    pastKeyValue1 = &model->responseContextDict.dicts[handles[0]]->pastKeyValues;
                    dictLocker.unlock();
                    if (!pastKeyValue1->empty()) {
                        model->HintPrefillTokens(&(*pastKeyValue1)[0].first, inputIds, prefillChunkSize);
                    }
                    auto prefillStartTime = std::chrono::system_clock::now();
                    for (int st = 0; st < len; ) {
                        int curLen = std::min(prefillChunkSize, len - st);
                        // Retrieve with the final prompt query before sampling.
                        if (model->kvMemConfig.enabled && !model->SupportsKvMemBatch() && curLen > 1 && st + curLen == len) {
                            --curLen;
                        }
                        auto chunkStartTime = std::chrono::system_clock::now();
                        Data curInput, curPositionIds;
                        SplitPrefillInput(inputIds, st, curLen, curInput);
                        {
                            curPositionIds.dataType = positionIds[0]->dataType;
                            curPositionIds.Resize({1, curLen});
                            curPositionIds.Allocate();
                            int unitSize = curPositionIds.unitSize;
                            memcpy(curPositionIds.cpuData,
                                   positionIds[0]->cpuData + st * unitSize,
                                   curLen * unitSize);
                        }

                        std::vector <int> curSeqLens = {curLen};
                        std::vector <Data*> curAttentionMasks = {nullptr};
                        std::vector <Data*> curPositionIdsVec = {&curPositionIds};
                        std::vector <std::pair <Data*, Data*> > curPastKeyValues;
                        for (int i = 0; i < model->block_cnt; i++) {
                            curPastKeyValues.push_back(std::make_pair(&(*pastKeyValue1)[i].first,
                                                                      &(*pastKeyValue1)[i].second));
                        }
                        bool oldIntermediateChunkedPrefill =
                            model->isIntermediateChunkedPrefill;
                        model->isIntermediateChunkedPrefill =
                            st + curLen < len &&
                            generationConfigs.size() == 1 &&
                            generationConfigs[0].IsSimpleGreedy();
                        try {
                            if (useGPUForward) {
                                ret = model->ForwardGPU(
                                    1, curInput, curAttentionMasks,
                                    curPositionIdsVec, curSeqLens,
                                    curPastKeyValues, generationConfigs,
                                    tokensManager, &logits);
                            } else {
                                ret = model->ForwardV2(
                                    1, curInput, curAttentionMasks,
                                    curPositionIdsVec, curSeqLens,
                                    curPastKeyValues, generationConfigs,
                                    tokensManager, &logits);
                            }
                        } catch (...) {
                            model->isIntermediateChunkedPrefill =
                                oldIntermediateChunkedPrefill;
                            throw;
                        }
                        model->isIntermediateChunkedPrefill =
                            oldIntermediateChunkedPrefill;
                        st += curLen;
                        if (st < len) {
                            dictLocker.lock();
                            auto contextIt = model->responseContextDict.dicts.find(handles[0]);
                            if (contextIt != model->responseContextDict.dicts.end() &&
                                (int)contextIt->second->allTokens.size() >= pageLen) {
                                contextIt->second->TryRecordPagedCache(model);
                            }
                            dictLocker.unlock();
                        }
                        if (model->verbose) {
                            auto chunkEndTime = std::chrono::system_clock::now();
                            float chunkSpend = GetSpan(chunkStartTime, chunkEndTime);
                            float totalSpend = GetSpan(prefillStartTime, chunkEndTime);
                            float chunkSpeed = chunkSpend > 0 ? curLen / chunkSpend : 0;
                            float avgSpeed = totalSpend > 0 ? st / totalSpend : 0;
                            printf("[Prompt] Long Prefill ... (%d/%d, %d%%). Speed: %f tokens / s.\n",
                                   st, len, st * 100 / len, chunkSpeed);
                        }
                    }
                } else {
                    auto batchStartTime = std::chrono::system_clock::now();
                    if (useGPUForward) {
                        ret = model->ForwardGPU(seqLens.size(), inputIds, attentionMasks,
                                                positionIds, seqLens, pastKeyValues, generationConfigs,
                                                tokensManager, &logits);
                    } else {
                        ret = model->ForwardV2(seqLens.size(), inputIds, attentionMasks,
                                               positionIds, seqLens, pastKeyValues, generationConfigs,
                                               tokensManager, &logits);
                    }
                    if (model->verbose) {
                        int prefillTokens = 0;
                        for (int i = 0; i < seqLens.size(); i++) {
                            if (seqLens[i] > 1) {
                                prefillTokens += seqLens[i];
                            }
                        }
                        if (prefillTokens > 0) {
                            auto batchEndTime = std::chrono::system_clock::now();
                            float batchSpend = GetSpan(batchStartTime, batchEndTime);
                            float prefillSpeed = batchSpend > 0 ? prefillTokens / batchSpend : 0;
                            printf("[Prompt] %d Tokens. Speed: %f tokens / s.\n", prefillTokens, prefillSpeed);
                        }
                    }
                }
                if (printProfile) {
                    PrintLoopProfile("new", seqLens, (int)ret.size(), profileStartTime);
                }

                const uint64_t nativeStepEndNs = nativeStepBeginNs ? FastllmObservationTimestampNs() : 0;
                diagnosticForward.Finish();
                forwardLocker.unlock();
                RequestDiagnosticBatchOperation diagnosticPublishWait(handles, "scheduler_publish_dict_lock_wait",
                    RequestDiagnosticResource("model.dictLocker", &model->dictLocker).c_str());
                dictLocker.lock();
                diagnosticPublishWait.Finish();

                // Prefill完成后立即Record，使其他请求可以尽早命中Prefix Cache
                for (int i = 0; i < (int)handles.size(); i++) {
                    ResponseContext *ctx = model->responseContextDict.dicts[handles[i]];
                    if (seqLens[i] > 1) {
                        RecordRequestPrefillProgress(ctx, seqLens[i]);
                        if (ctx->intParams["event_prefill"] == 0) {
                            FastllmEvent("prefill", ctx->requestId, "prefill",
                                         "tokens=%d", seqLens[i]);
                            ctx->intParams["event_prefill"] = 1;
                        }
                    } else {
                        if (ctx->intParams["event_decode"] == 0) {
                            FastllmEvent("decode", ctx->requestId, "decode",
                                         "phase=output");
                            ctx->intParams["event_decode"] = 1;
                        }
                    }
                    if (seqLens[i] > 1) {
                        if ((int)ctx->allTokens.size() >= pageLen) {
                            ctx->TryRecordPagedCache(model);
                        }
                    }
                }

                if (model->verbose) {
                    genTokens += seqLens.size();
                    auto nowTime = std::chrono::system_clock::now();
                    float spend = GetSpan(lastRecordTime, nowTime);
                    if (spend > 1) {
                        int logPending = (int)orders.size() - currentActivate;
                        float kvUsage = totalPages > 0 ? busyPages * 100.0f / totalPages : 0;
                        printf("[Decode] alive = %d, pending = %d, context usages: %.1f%%, Speed: %f tokens / s.\n", currentActivate, logPending, kvUsage, (float)genTokens / spend);
                        fflush(stdout);
                        lastRecordTime = nowTime;
                        genTokens = 0;
                    }
                }

                for (int i = 0; i < handles.size(); i++) {
                    ResponseContext *ctx = tokenContexts[i];
                    const bool nativePrompt = ctx->curTokens == 0;
                    if ((int)ret.size() != (int)handles.size()) {
                        // The forward returned a short result because the request
                        // was aborted mid-prefill. Never index past the vector;
                        // mark the context ending and let the abort path release it.
                        ctx->isEnding = true;
                        continue;
                    }
                    int curRet = ret[i];
                    // The first committed token of a prompt step is the prompt
                    // commit; pending speculative tokens popped below are decode.
                    bool commitPrompt = nativePrompt;
                    do {
                        if (curRet == model->eos_token_id || model->eos_token_ids.find(curRet) != model->eos_token_ids.end()) {
                            ctx->isEnding = true;
                            ctx->TryRecordPagedCache(model);
                            FastllmEvent("output", ctx->requestId, "native_generation_finished",
                                         "reason=eos output_tokens=%d", ctx->curTokens);
                        } else {
                            auto itStopTk = ctx->generationConfig.stop_token_ids.find(curRet);
                            if (itStopTk != ctx->generationConfig.stop_token_ids.end()) {
                                ctx->isEnding = true;
                                ctx->TryRecordPagedCache(model);
                                FastllmEvent("output", ctx->requestId, "native_generation_finished",
                                             "reason=stop output_tokens=%d", ctx->curTokens);
                            }
                        }
                        if (ctx->isEnding == false) {
                            model->UpdateToolCallConstraintState(ctx, curRet);
                            if (ctx->currentTokens.size() == 1) {
                                ctx->currentTokens[0] = curRet;
                            } else {
                                ctx->currentTokens.assign(1, curRet);
                            }
                            ctx->resultTokenQueue.push(curRet);
                            QueueGeneratedResultLogits(ctx, logits, i);
                            ctx->allTokens.push_back(curRet);
                            if (ctx->generationConfig.NeedsTokenHistory()) {
                                ctx->tokens.Push(curRet);
                            }
                            ctx->curTokens++;
                            RecordRequestNativeCommit(ctx, commitPrompt);
                            commitPrompt = false;
                            if (ctx->curTokens == ctx->generationConfig.output_token_limit) {
                                ctx->isEnding = true;
                                ctx->TryRecordPagedCache(model);
                                FastllmEvent("output", ctx->requestId, "native_generation_finished",
                                             "reason=output_limit output_tokens=%d", ctx->curTokens);
                            } else if ((maxTotalLens > 0 && (int)ctx->allTokens.size() >= maxTotalLens) ||
                                       ctx->allTokens.size() >= model->max_positions) {
                                ctx->isEnding = true;
                                ctx->TryRecordPagedCache(model);
                                FastllmEvent("output", ctx->requestId, "native_generation_finished",
                                             "reason=context_limit output_tokens=%d", ctx->curTokens);
                            }
                        }
                        if (ctx->isEnding || !model->PopPendingResponseToken(ctx, curRet, curRet)) break;
                        ++ctx->intParams["index"];
                        ++ctx->preTokens;
                        if (model->verbose) ++genTokens;
                    } while (true);
                    RecordRequestNativeStep(ctx, nativePrompt, false, nativePrompt ? seqLens[i] : 0,
                                            nativeStepBeginNs, nativeStepEndNs,
                                            singleContext == ctx ? ctx->nativeGeneration.visionElapsedNs - nativeVisionBeforeNs : 0);
                    ReportRequestProgress(ctx, nativePrompt ? "prefill" : "decode", ctx->isEnding);
                }
                model->NotifyResponseReady();
                ReleasePendingResultLogits(logits);
            } else {
                // 没有任何请求可以调度时，等待新请求
            }

            for (int i = 0; i < ownedAttentionMasks.size(); i++) {
                delete ownedAttentionMasks[i];
            }
            for (int i = 0; i < ownedPositionIds.size(); i++) {
                delete ownedPositionIds[i];
            }

            if (seqLens.size() == 0) {
                diagnosticSelect.Finish();
                RequestDiagnosticBatchOperation diagnosticWait(RequestDiagnosticHandlesForModel(model),
                    "scheduler_condition_wait", "model.dictCV");
                if (!orders.empty() || pendingPD || pendingReceivers) {
                    model->dictCV.wait_for(dictLocker, std::chrono::milliseconds(10));
                } else {
                    model->dictCV.wait(dictLocker);
                }
            }
        }
    }

    bool basellm::CanReplayKV(const ResponseContext &context) const {
        return context.multimodalInput.empty() && context.prefixImages.empty() && !context.pdPending;
    }

    int basellm::KVReservationTokens(const ResponseContext &context, int limit, int horizon) const {
        int64_t end = limit;
        const int output = context.generationConfig.output_token_limit;
        if (output > 0) end = std::min(end, int64_t(context.inputTokens) + output - 1);
        if (horizon > 0 && CanReplayKV(context)) {
            const int64_t length = std::max<int64_t>(context.inputTokens, context.allTokens.size());
            end = std::min(end, length + horizon - 1);
        }
        return static_cast<int>(std::max<int64_t>(1, end));
    }

    int basellm::GetKVAdmissionWindow() const {
        if (kvAdmissionReserve == 0 || pdRuntime || !SupportsKVReplay())
            return 0;
        if (ManagesPagedKVAdmission()) {
            // Keep speculative admission useful on small pools as well as long-context servers.
            return kvAdmissionReserve < 0 ? std::min(4096LL, std::max<long long>(GetPageLen(),
                tokensLimit / (8LL * std::max(1, maxBatch)))) : kvAdmissionReserve;
        }
        if (!prefillScheduling.chunked || prefillBatchPolicy.targetTokens <= 0 ||
            !SupportsPrefillBatching() || !SupportsSharedPagedKVPool()) return 0;
        return kvAdmissionReserve < 0 ? 4096 : kvAdmissionReserve;
    }

    bool basellm::RunDecodePipeline(std::unique_lock<std::mutex> &dictLock,
                                    int batchLimit, int totalLimit, long long *generatedTokens,
                                    std::chrono::system_clock::time_point *lastRecordTime,
                                    const std::set<int> *admittedPD, const std::set<int> *waitingPD) {
        // Cache snapshots require an explicit adapter contract. Sampling that
        // depends on published CPU history still uses the ordinary path below.
        const int verifiedWidth = VerifiedDecodeWidth();
        if ((!verifiedWidth && !SupportsDecodePipeline()) || isFree ||
            (saveHistoryChat && !SupportsDecodePipelineHistory())) return false;
        if (verifiedWidth && pollPDBeforeVerifiedDecode) {
            // A ready receiver can itself make the eligibility scan decline.
            // Consume the yield here so the post-admission retry does not lose
            // another target round after the scheduler has already polled PD.
            pollPDBeforeVerifiedDecode = false;
            if (!admittedPD && !waitingPD) return false;
        }
        std::vector<ResponseContext *> contexts;
        bool preparePD = false;
        for (auto &entry : responseContextDict.dicts) {
            auto *c = entry.second;
            if (c->isEnding) continue;
            // Network I/O owns only reserved receive storage. Keep decoding
            // ready requests until admission/import needs the model thread.
            if (!c->isAbort && (c->IsPDTransferPending() || (waitingPD && waitingPD->count(entry.first))))
                continue;
            if (!c->isAbort && c->NeedsPDSubmission()) {
                preparePD = true;
                continue;
            }
            const bool first = c->curTokens == 0 && admittedPD && admittedPD->count(entry.first) &&
                c->pdPending && !c->HasPendingPD() && c->preTokens > 0;
            if (c->isAbort || (!first && c->NeedsPrefill()) || c->currentTokens.size() != 1 ||
                c->generationConfig.NeedsTokenHistory() || c->generationConfig.output_logits ||
                !c->multimodalInput.empty() || c->HasPendingPD()) return false;
            // Bind the first grammar state before the sampler compiles it. Use
            // a copy just as the ordinary scheduler does for per-step masks.
            if (first && c->generationConfig.tool_call_grammar) {
                auto config = c->generationConfig;
                PrepareToolCallConstraint(c, config);
            }
            contexts.push_back(c);
        }
        if (contexts.empty() || contexts.size() > (size_t)batchLimit) return false;
        // A chain can bypass admission for many steps. Reserve for all rows, including a
        // partial-page copy and an unaligned append, then return to the scheduler to renew.
        long long safeDecodeSteps = LLONG_MAX;
        if (GetKVAdmissionWindow() > 0) {
            auto *pool = GetPagedKVCacheBudgetManager(contexts.front());
            if (pool && (long long)pool->maxPages * pool->pageLen >= max_positions) {
                std::lock_guard<std::mutex> guard(pool->pageIndexLocker);
                const long long pagesPerRow = pool->FreePageCount() / (long long)contexts.size();
                safeDecodeSteps = (pagesPerRow - 1) * pool->pageLen;
                if (safeDecodeSteps <= 0) return false;
            }
        }
        if (verifiedWidth) {
            if (safeDecodeSteps < verifiedWidth) return false;
            return RunVerifiedDecode(contexts, dictLock, totalLimit, safeDecodeSteps, generatedTokens, lastRecordTime);
        }
        auto pipeline = CreateDecodePipeline(contexts);
        if (!pipeline || (preparePD && !pipeline->CanPreparePDReceive())) return false;
        std::unordered_set<ResponseContext *> admitted(contexts.begin(), contexts.end());
        auto needsScheduler = [&](ResponseContext *c) {
            return c->isAbort || (!c->IsPDTransferPending() &&
                !(c->NeedsPDSubmission() && pipeline->CanPreparePDReceive()));
        };
        auto stopToken = [&](ResponseContext *c, int token) {
            return token == eos_token_id || eos_token_ids.count(token) ||
                c->generationConfig.stop_token_ids.count(token);
        };
        auto reachesLimit = [&](ResponseContext *c, int additional) {
            return (c->generationConfig.output_token_limit > 0 &&
                    c->curTokens + additional >= c->generationConfig.output_token_limit) ||
                (totalLimit > 0 && c->allTokens.size() + additional >= (size_t)totalLimit) ||
                c->allTokens.size() + additional >= (size_t)max_positions;
        };
        auto collect = [&](int slot) {
            auto tokens = pipeline->Collect(slot);
            if (tokens.size() != contexts.size())
                throw std::runtime_error("Invalid decode pipeline result size.");
            return tokens;
        };
        auto publish = [&](const std::vector<int> &tokens) {
            for (size_t row = 0; row < contexts.size(); ++row) {
                auto *&c = contexts[row];
                if (!c) continue;
                if (!c->isEnding && !c->isAbort) {
                    ++c->intParams["index"]; ++c->preTokens;
                    const int token = tokens[row];
                    if (!stopToken(c, token)) {
                        UpdateToolCallConstraintState(c, token);
                        c->currentTokens[0] = token;
                        c->resultTokenQueue.push(token);
                        c->allTokens.push_back(token);
                        ++c->curTokens;
                        if (generatedTokens) ++*generatedTokens;
                        if (!reachesLimit(c, 0)) continue;
                    }
                    c->isEnding = true;
                    c->TryRecord(this);
                }
                admitted.erase(c);
                c = nullptr;
            }
            NotifyResponseReady();
            // A continuous chain need not visit the ordinary scheduler for
            // seconds. Report its published tokens without breaking GPU overlap.
            if (verbose && generatedTokens && lastRecordTime) {
                const auto now = std::chrono::system_clock::now();
                const float seconds = GetSpan(*lastRecordTime, now);
                if (seconds > 1) {
                    int alive = 0, pending = 0;
                    long long contextLength = 0;
                    for (const auto &entry : responseContextDict.dicts) {
                        const auto *c = entry.second;
                        if (c->isEnding) continue;
                        if (c->curTokens > 0 && !c->HasPendingPD()) {
                            ++alive; contextLength += c->allTokens.size();
                        } else ++pending;
                    }
                    printf("[Decode] alive = %d, pending = %d, contextLen = %lld, Speed: %f tokens / s.\n",
                           alive, pending, contextLength, (float)*generatedTokens / seconds);
                    fflush(stdout);
                    *lastRecordTime = now; *generatedTokens = 0;
                }
            }
        };
        dictLock.unlock();
        std::unique_lock<std::mutex> forwardLock(forwardLocker);
        try {
            int slot = 0;
            const bool submitted = pipeline->Submit(slot);
            --safeDecodeSteps;
            dictLock.lock();
            if (!submitted) return false;
            for (;;) {
                // New work, cancellation, limits and config-sensitive requests
                // break the chain. Drain the already submitted token first.
                bool chain = !isFree && safeDecodeSteps > 0;
                for (auto *c : contexts) {
                    chain = chain && !c->isAbort && !c->isEnding &&
                        (c->generationConfig.output_token_limit <= 0 ||
                         c->curTokens + 2 <= c->generationConfig.output_token_limit) &&
                        (totalLimit <= 0 || c->allTokens.size() + 2 <= (size_t)totalLimit) &&
                        c->allTokens.size() + 2 <= (size_t)max_positions;
                }
                for (auto &entry : responseContextDict.dicts) {
                    auto *c = entry.second;
                    if (c->isEnding || admitted.count(c)) continue;
                    if (needsScheduler(c)) chain = false;
                    else if (!isFree && c->NeedsPDSubmission()) PreparePendingPD(c);
                }
                dictLock.unlock();
                const bool next = chain && pipeline->Submit(1 - slot, slot);
                if (next) --safeDecodeSteps;
                auto tokens = collect(slot);
                dictLock.lock();
                if (!next) {
                    publish(tokens);
                    pipeline->Drain();
                    return true;
                }
                std::vector<int> retiring;
                for (size_t row = 0; row < contexts.size(); ++row) {
                    auto *c = contexts[row];
                    if (c->isAbort || c->isEnding || stopToken(c, tokens[row]) || reachesLimit(c, 1))
                        retiring.push_back(row);
                }
                if (isFree || !retiring.empty()) {
                    bool rowFence = false;
                    if (!isFree) {
                        dictLock.unlock();
                        rowFence = pipeline->WaitForRetiringRows(retiring);
                        dictLock.lock();
                    }
                    if (rowFence) {
                        // Consumers can now remove terminal contexts. publish
                        // clears their pointers before releasing dictLocker.
                        publish(tokens);
                        dictLock.unlock();
                    }
                    auto tail = collect(1 - slot);
                    if (rowFence) dictLock.lock();
                    if (!rowFence) {
                        pipeline->Drain();
                        publish(tokens);
                    }
                    publish(tail);
                    if (!rowFence || isFree) return true;

                    // The old tickets are both consumed. Continue with the
                    // survivors directly unless another request needs admission.
                    contexts.erase(std::remove(contexts.begin(), contexts.end(), nullptr), contexts.end());
                    if (contexts.empty()) return true;
                    for (const auto &entry : responseContextDict.dicts) {
                        auto *c = entry.second;
                        if (c->isEnding) {
                            // A slow client may keep the response queue for the
                            // entire next chain. Retire its physical KV now.
                            c->pdPending.reset();
                            OnResponseContextFinished(c);
                        } else if (!admitted.count(c) && needsScheduler(c)) {
                            return true;
                        }
                    }
                    if (safeDecodeSteps == 0) return true;
                    pipeline.reset();
                    pipeline = CreateDecodePipeline(contexts);
                    if (!pipeline) return true;
                    dictLock.unlock();
                    slot = 0;
                    const bool restarted = pipeline->Submit(slot);
                    --safeDecodeSteps;
                    dictLock.lock();
                    if (!restarted) return true;
                    continue;
                }
                publish(tokens);
                slot = 1 - slot;
            }
        } catch (const std::exception &error) {
            // Never retry a possibly submitted collective or reuse its cache.
            if (pipeline) pipeline->Drain();
            if (!dictLock.owns_lock()) dictLock.lock();
            fprintf(stderr, "[Fastllm] decode pipeline failed: %s\n", error.what());
            for (auto *c : contexts) if (c) { c->isEnding = true; c->error = ResponseContextErrorRuntime; }
            NotifyResponseReady();
            return true;
        }
    }

    const char *basellm::MultimodalRequestError() const {
        if (kvMemConfig.enabled) return "KVMem currently supports text-only requests";
        const auto *layout = dynamic_cast<const parallel::AttentionParallelModel *>(this);
        return layout ? layout->AttentionParallelMediaError() : nullptr;
    }

    int basellm::LaunchResponseTokens(const std::vector<int> &inputTokens,
                                      const fastllm::GenerationConfig &generationConfig,
                                      const std::map <std::string, std::vector <Data*> > &multimodalInput,
                                      const RequestMetadata &metadata) {
        if (metadata.sessionKey.size() > 512)
            throw std::invalid_argument("session key exceeds 512 bytes");
        if (!multimodalInput.empty()) {
            if (const char *error = MultimodalRequestError()) throw std::invalid_argument(error);
        }
        mainLoopLocker.lock();
        if (mainLoop == nullptr) {
            if (mainLoop == nullptr) {
                if (this->UseModelSpecificScheduler()) {
                    mainLoop = new std::thread([](basellm *model) {
                        model->RunModelSpecificScheduler();
                    }, this);
                } else {
                    bool useNewEngine = this->use_new_engine;
                    const char *envVal = std::getenv("USE_OLD_ENGINE");
                    if (envVal != nullptr) {
                        std::string val(envVal);
                        std::transform(val.begin(), val.end(), val.begin(), ::tolower);
                        if (val == "on" || val == "1") {
                            useNewEngine = false;
                        }
                    }
                    if (useNewEngine) {
                        if (this->CanUseGPUForward()) {
                            mainLoop = new std::thread([](basellm *model) {
                                model->GPUMainLoop();
                            }, this);
                        } else {
                            mainLoop = new std::thread([](basellm *model) {
                                model->NewMainLoop();
                            }, this);
                        }
                    } else {
                mainLoop = new std::thread([](basellm *model) {
                    long long kvCacheLimit = 16LL << 30;
#ifdef USE_CUDA
                    auto freeSizes = FastllmCudaGetFreeSizes();
                    auto dmap = GetDeviceMap();
                    std::set <int> deviceIds;
                    std::map <int, int> ratios;
                    for (auto &it : dmap) {
                        if (StartWith(it.first, "cuda")) {
                            for (int id : ParseDeviceIds(it.first, "cuda", ratios)) {
                                deviceIds.insert(id);
                            }
                        }
                    }
                    if (deviceIds.size() == 0) {
                        deviceIds.insert(0);
                    }
                    kvCacheLimit = 0;
                    for (int id : deviceIds) {
                        if (id < freeSizes.size()) {
                            kvCacheLimit += std::max(freeSizes[id] * 3 / 4, freeSizes[id] - (2LL << 30));
                        }
                    }
                    if (kvCacheLimit == 0) {
                        kvCacheLimit = 16LL << 30;
                    }
#endif
                    if (model->kvCacheLimit > 0) {
                        kvCacheLimit = model->kvCacheLimit;
                    }

                    int maxTotalLens = kvCacheLimit / 1024 / 1024;
                    if (model->elementsInKVCachePerToken > 0) {
                        long long bytesPerToken = GetDataBytes(model->kvCacheDataType, 1, model->elementsInKVCachePerToken);
                        if (bytesPerToken > 0) {
                            maxTotalLens = kvCacheLimit / bytesPerToken;
                        }
                    } else {
                        maxTotalLens = kvCacheLimit / 1024 / 1024;
                    }
                    if (fastllm::GetMaxTokens() > 0) {
                        maxTotalLens = fastllm::GetMaxTokens();
                    }
                    if (model->tokensLimit > 0) {
                        maxTotalLens = model->tokensLimit;
                    }

                    int maxBatch = std::max(1, std::min(512, maxTotalLens / 128));
                    if (model->maxBatch > 0) {
                        maxBatch = model->maxBatch;
                    }
                    maxBatch = NormalizeMaxBatchByModelCapability(model, maxBatch);

                    model->tokensLimit = maxTotalLens;
                    int limit = maxTotalLens;
                    model->promptLimit = limit * 3 / 4;

                    if (model->verbose) {
                        printf("Fastllm KV Cache Limit: %f MB.\n", (double)kvCacheLimit / 1e6);
                        printf("Fastllm KV Cache Token limit: %d tokens.\n", maxTotalLens);
                        printf("Fastllm Prompt Token limit: %d tokens.\n", std::min(model->max_positions, model->promptLimit));
                        printf("Fastllm Batch limit: %d.\n", maxBatch);
                    }

                    auto lastRecordTime = std::chrono::system_clock::now();
                    long long genTokens = 0;
                    const bool printProfile = GetFastllmEnv().printProfile;
                    const bool traceInference = inference_trace::Enabled();
                    // Naive uses the base one-token position convention. Keep
                    // scalar views alive across steps; prefill and other models
                    // still go through their virtual input builder.
                    const bool fastDecodeInput = model->model_struct == "naive_n05_flash";
                    // V4.1 inherits the base scalar position formula. Share the
                    // preallocated position views without changing pipeline admission.
                    const char *scalarDecode = std::getenv("FASTLLM_DSV41_SCALAR_DECODE");
                    const bool ernieDecode = model->model_struct == "ernie5_5_moe";
                    const bool scalarPosition = fastDecodeInput || ernieDecode || (model->model_struct == "deepseek_v41" &&
                        scalarDecode && std::string(scalarDecode) == "1");
                    std::vector<std::vector<int>> verifiedSuffixes;
                    std::vector<float> decodePositions(scalarPosition ? maxBatch : 0);
                    std::vector<Data> decodePositionIds;
                    if (scalarPosition) decodePositionIds.reserve(maxBatch);
                    const bool allowBatchPrefill = (maxBatch > 1 || model->prefillScheduling.chunked) && model->SupportsPrefillBatching() &&
                                              model->prefillBatchPolicy.targetTokens > 0;
                    const bool fixedKvSlots = model->kvMemConfig.enabled && model->SupportsKvMemBatch();
                    const bool sharedKvPool = model->SupportsSharedPagedKVPool();
                    const bool modelPageAdmission = model->ManagesPagedKVAdmission();
                    const bool growthReserved = sharedKvPool || modelPageAdmission;
                    const int maxPromptTokens = model->max_positions - (sharedKvPool ? 1 : 0);
                    const int kvAdmissionWindow = model->GetKVAdmissionWindow();
                    const bool managedReplay = modelPageAdmission && kvAdmissionWindow > 0;
                    if (model->kvAdmissionReserve > 0 && kvAdmissionWindow == 0)
                        fprintf(stderr, "[Fastllm] KV admission reserve unavailable for this configuration; using full reservation.\n");
                    bool recoveringKV = false;
                    const int prefillChunk = model->GetChunkedPrefillSize();
                    const int prefillBatchLimit = model->GetBatchedPrefillTokenLimit();
                    // Keep empty per-request history slots for sampling fallbacks,
                    // without allocating and destroying their queues every token.
                    LastTokensManager tokensManager;
                    tokensManager.units.reserve(maxBatch);
                    PagedPrefixPreviewExecutor prefixPreviewExecutor;
                    const auto scheduling = model->prefillScheduling;
                    const int prefillGroups = std::max(1, model->GetPrefillBatchGroups());
                    const int scheduledChunk = scheduling.balanceDP
                        ? std::min(prefillChunk, std::max(1, prefillBatchLimit / prefillGroups)) : prefillChunk;
                    PrefillDecodeBudget decodeBudget;
                    bool replanEager = false;
                    std::vector<std::pair<Data *, Data *>> pastKeyValues;
                    std::vector<uint64_t> bindingGenerations;
                    const bool reuseBindings = ernieDecode || (fastDecodeInput && model->IsPDDecode());
                    if (reuseBindings) bindingGenerations.resize(maxBatch);
                    pastKeyValues.reserve(size_t(maxBatch) * model->block_cnt);
                    while (true) {
                        std::unique_ptr<inference_trace::Step> trace;
                        if (traceInference) trace.reset(new inference_trace::Step());
                        std::vector <Data*> attentionMasks;
                        std::vector <Data*> positionIds;
                        std::vector <Data*> ownedPositionIds;
                        std::vector <float> ids;
                        std::vector <int> seqLens;
                        int prefillTokens = 0;
                        std::vector <int> handles;
                        std::vector<ResponseContext *> selectedContexts;
                        std::vector <GenerationConfig> generationConfigs;
                        std::vector <std::vector <float>* > logits;

                        RequestDiagnosticBatchOperation diagnosticDictWait(RequestDiagnosticHandlesForModel(model),
                            "scheduler_dict_lock_wait", RequestDiagnosticResource("model.dictLocker", &model->dictLocker).c_str());
                        attentionMasks.reserve(maxBatch);
                        positionIds.reserve(maxBatch);
                        ids.reserve(maxBatch);
                        seqLens.reserve(maxBatch);
                        handles.reserve(maxBatch);
                        generationConfigs.reserve(maxBatch);
                        logits.reserve(maxBatch);

                        if (trace) trace->Mark("allocation_ms");
                        std::unique_lock<std::mutex> dictLocker(model->dictLocker);
                        diagnosticDictWait.Finish();
                        RequestDiagnosticBatchOperation diagnosticSelect(RequestDiagnosticHandlesForModel(model),
                            "scheduler_select", RequestDiagnosticResource("model.dictLocker", &model->dictLocker).c_str());
                        if (trace) trace->Mark("dict_lock_ms");
                        if (model->isFree) break;
                        const bool pendingReceivers = model->ReapPDReceivers();
                        const bool tryPipeline = !replanEager;
                        replanEager = false;
                        if (tryPipeline && model->RunDecodePipeline(dictLocker, maxBatch, maxTotalLens, &genTokens, &lastRecordTime)) continue;
                        auto &forwardLocker = model->forwardLocker;

                        inference_trace::DetailRegion retireRegion("retire_requests");
                        auto *detail = inference_trace::CurrentDetail();
                        if (detail) detail->Count("requests_scanned", model->responseContextDict.dicts.size());
                        // 首先把已经abort的请求删除掉
                        std::set <int> abortHandles;
                        for (auto &it: model->responseContextDict.dicts) {
                            if (it.second->isAbort) {
                                it.second->TryRecord(model);
                                abortHandles.insert(it.first);
                            }
                        }
                        if (detail) detail->Count("aborted", abortHandles.size());
                        for (auto &it : abortHandles) {
                            inference_trace::DetailSpan removeTrace("remove_context", detail);
                            model->RemoveResponseContext(it);
                        }

                        model->FlushPDAnnouncements();
                        std::set<int> waitingPD;
                        bool hasPrefillRequests = false;
                        bool batchPrefill = allowBatchPrefill;
                        int batchKey = 0;
                        for (auto &entry : model->responseContextDict.dicts) {
                            if (entry.second->isEnding) continue;
                            if (!model->PollPendingPD(entry.second, maxTotalLens) && entry.second->pdPending)
                                waitingPD.insert(entry.first);
                            else if (entry.second->NeedsPrefill()) {
                                if (batchPrefill) {
                                    const int key = model->GetPrefillBatchKey(*entry.second, prefillChunk);
                                    batchPrefill = key >= 0 && (!hasPrefillRequests || key == batchKey);
                                    batchKey = key;
                                }
                                hasPrefillRequests = true;
                            }
                        }
                        for (auto &entry : model->responseContextDict.dicts)
                            if (entry.second->isEnding) {
                                if (detail) detail->Count("finished");
                                inference_trace::DetailSpan finishedTrace("finish_context", detail);
                                entry.second->pdPending.reset();
                                model->OnResponseContextFinished(entry.second);
                            }
                        retireRegion.Stop();
                        if (trace) trace->Mark("retire_requests_ms");

                        int limit = maxTotalLens;

                        // A TP root may expose only a non-owning cache view.
                        // Ask the model for its pool instead of interpreting
                        // that view's used-page capacity as contiguous growth.
                        auto *pagedManager = model->GetPagedKVCacheManager(model->kvCacheId, true);
                        const bool preallocatedPagedCache = pagedManager != nullptr &&
                            pagedManager->type == PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE &&
                            pagedManager->pageLen > 0 && pagedManager->maxPages > 0;
                        const int pageLen = preallocatedPagedCache ? pagedManager->pageLen : 1;
                        const long long pagedTokenLimit = preallocatedPagedCache
                            ? std::min(((long long)limit + pageLen - 1) / pageLen,
                                       (long long)pagedManager->maxPages) * pageLen
                            : 0;
                        auto allocatedTokens = [](const Data &root) -> long long {
                            const Data &cache = root.multiDeviceData && !root.multiDeviceDatas.empty() &&
                                root.multiDeviceDatas.begin()->second->isPagedKVCache
                                ? *root.multiDeviceDatas.begin()->second : root;
                            if (cache.isPagedKVCache) {
                                return (long long)cache.pageIndex.size() * cache.pageLen;
                            }
                            return cache.expansionDims.size() > 1 ? cache.expansionDims[1] : 0;
                        };
                        long long lenSum = 0;
                        auto restoreSelectedPrefix = [&](ResponseContext *ctx) {
                            const auto &cache = ctx->pastKeyValues[model->kvCacheId].first;
                            const auto before = allocatedTokens(cache);
                            if (!modelPageAdmission) RestoreResidentPrefix(model, ctx);
                            if (ctx->isEnding) return false;
                            RestoreDeferredHistory(model, ctx);
                            lenSum += allocatedTokens(cache) - before;
                            return true;
                        };
                        int currentActivate = 0;
                        // Shared pools already reserve decode growth at admission. Only
                        // a runnable prompt can consume a new reservation this turn.
                        if (!growthReserved || !preallocatedPagedCache || hasPrefillRequests) {
                            for (const auto &it : model->responseContextDict.dicts) {
                                const auto allocated = allocatedTokens(it.second->pastKeyValues[model->kvCacheId].first);
                                lenSum += allocated;
                                currentActivate += allocated > 0;
                            }
                        }
                        auto reservePagedAppend = [&](const Data &cache, int append) {
                            // Shared KV pools reserve growth through the requested
                            // output limit at admission, using physical pages.
                            if (growthReserved) return true;
                            const long long length = cache.dims.size() > 1 ? cache.dims[1] : 0;
                            const long long required = (length + append + pageLen - 1) / pageLen * pageLen;
                            const long long additional = std::max(0LL, required - allocatedTokens(cache));
                            if (lenSum + additional > pagedTokenLimit) return false;
                            lenSum += additional;
                            return true;
                        };
                        // Count free/reclaimable physical pages once, not every
                        // request's logical prefix. Shared prefixes may make
                        // the sum of request lengths much larger than the pool.
                        auto freePagedPages = [&](PagedCacheManager *manager) -> long long {
                            AssertInFastLLM(manager != nullptr && manager->pageLen == pageLen,
                                "Request has no compatible physical KV admission domain");
                            std::lock_guard<std::mutex> guard(manager->pageIndexLocker);
                            return manager->FreePageCount();
                        };
                        auto remainingPages = [&](ResponseContext *ctx, int horizon) -> long long {
                            const Data &root = ctx->pastKeyValues[model->kvCacheId].first;
                            const Data &cache = root.multiDeviceData && !root.multiDeviceDatas.empty()
                                ? *root.multiDeviceDatas.begin()->second : root;
                            long long end = model->max_positions;
                            const int output = ctx->generationConfig.output_token_limit;
                            if (output > 0)
                                end = std::min(end, (long long)ctx->allTokens.size() +
                                                   output - ctx->curTokens);
                            if (horizon > 0) end = std::min(end, (long long)ctx->allTokens.size() + horizon);
                            // The final sampled token does not need its own KV.
                            const long long pages = (std::max(0LL, end - 1) + pageLen - 1) / pageLen;
                            long long extra = std::max(0LL, pages - allocatedTokens(root) / pageLen);
                            if (cache.isPagedKVCache && !cache.pageIndex.empty() &&
                                cache.dims.size() > 1 && cache.dims[1] % pageLen) {
                                std::lock_guard<std::mutex> guard(cache.pagedKVCacheData->pageIndexLocker);
                                extra += cache.pagedKVCacheData->pageRefCount[cache.pageIndex.back()] > 1;
                            }
                            return extra;
                        };
                        auto canReplay = [&](ResponseContext *ctx) {
                            return kvAdmissionWindow > 0 && preallocatedPagedCache && model->CanReplayKV(*ctx) &&
                                (managedReplay || (long long)pagedManager->maxPages * pageLen >= model->max_positions);
                        };
                        auto reserveHorizon = [&](ResponseContext *ctx) {
                            return canReplay(ctx) && !recoveringKV ? kvAdmissionWindow : 0;
                        };
                        std::map<PagedCacheManager *, long long> reservedPages;
                        bool recoveryRequestsLive = false;
                        int activeDecode = 0, activeRequests = 0;
                        std::vector<PrefillGroupLoad> groupLoads(prefillGroups);
                        if (hasPrefillRequests || batchPrefill || sharedKvPool || managedReplay) for (auto &entry : model->responseContextDict.dicts) {
                            auto *ctx = entry.second;
                            if (recoveringKV && ctx->originalCachedInputTokens >= 0 && !ctx->isEnding)
                                recoveryRequestsLive = true;
                            if (ctx->isEnding) {
                                // Finished output may still own a private sliding-window slot until drained.
                                if (hasPrefillRequests && preallocatedPagedCache &&
                                    allocatedTokens(ctx->pastKeyValues[model->kvCacheId].first) > 0)
                                    ++activeRequests;
                                continue;
                            }
                            if (!ctx->NeedsPrefill() || ctx->prefillOffset > 0) {
                                // Rolling admission also checks for replay pressure during decode.
                                if (sharedKvPool && (hasPrefillRequests || kvAdmissionWindow > 0))
                                    reservedPages[model->GetPagedKVCacheBudgetManager(ctx)] += remainingPages(ctx, reserveHorizon(ctx));
                                ++activeRequests;
                                if (!ctx->NeedsPrefill()) {
                                    ++activeDecode;
                                    if (batchPrefill) ++groupLoads.at(model->GetPrefillBatchGroup(ctx)).decoding;
                                }
                            }
                        }
                        auto restartPrefill = [&](ResponseContext *ctx) {
#if defined(FASTLLM_DISK_PREFIX_CACHE)
                            model->ResetPersistentPrefixRestore(ctx);
#endif
                            if (ctx->replayingKV) {
                                model->ReleaseKVForReplay(ctx);
                            } else {
                                model->OnResponseContextRemoved(ctx);
                                for (auto &kv : ctx->pastKeyValues) {
                                    ReleasePagedCachePages(kv.first, true);
                                    ReleasePagedCachePages(kv.second, true);
                                }
                            }
                            ctx->currentTokens = ctx->allTokens;
                            ctx->cacheLen = ctx->preTokens = ctx->prefillOffset = 0;
                            ctx->intParams.clear();
                            ctx->prefillPreview.reset();
                            if (!ctx->replayingKV) model->OnResponseContextCreated(ctx);
                        };
                        auto retractForReplay = [&](ResponseContext *ctx) {
                            if (ctx->originalCachedInputTokens < 0) ctx->originalCachedInputTokens = ctx->cacheLen;
                            if (model->verbose)
                                std::printf("[Fastllm] KV pressure: pausing request after %d output tokens; %zu tokens to replay.\n",
                                            ctx->curTokens, ctx->allTokens.size());
                            ctx->replayingKV = true;
                            restartPrefill(ctx);
                            recoveringKV = true;
                        };
                        // A short forecast can exhaust the budget while the next forward
                        // still fits. Retract only when a real step would no longer fit.
                        bool mustRetract = managedReplay && activeRequests > 1 && !model->HasKVForNextStep();
                        if (kvAdmissionWindow > 0 && !reservedPages.empty()) {
                            const long long available = freePagedPages(reservedPages.begin()->first);
                            if (reservedPages.begin()->second > available) {
                                long long needed = 0;
                                for (const auto &entry : model->responseContextDict.dicts) {
                                    auto *ctx = entry.second;
                                    if (!ctx->isEnding && (!ctx->NeedsPrefill() || ctx->prefillOffset))
                                        needed += remainingPages(ctx, canReplay(ctx) ? 1 : 0);
                                }
                                mustRetract |= needed > available;
                            }
                        }
                        if (mustRetract) {
                            ResponseContext *victim = nullptr;
                            for (const auto &entry : model->responseContextDict.dicts) {
                                auto *ctx = entry.second;
                                if (ctx->isEnding || (ctx->NeedsPrefill() && !ctx->prefillOffset) || !canReplay(ctx)) continue;
                                if (!victim || ctx->queuedAt > victim->queuedAt) victim = ctx;
                            }
                            if (victim) {
                                retractForReplay(victim);
                                continue;
                            }
                        }
                        // Requests that survived or resumed under pressure get full credit until
                        // the retracted cohort exits. Continuous arrivals need not drain to idle.
                        if (!recoveryRequestsLive) recoveringKV = false;
                        auto reserveSharedRequest = [&](ResponseContext *ctx) {
                            auto *domain = model->GetPagedKVCacheBudgetManager(ctx);
                            const long long needed = remainingPages(ctx, reserveHorizon(ctx));
                            if (reservedPages[domain] + needed > freePagedPages(domain)) {
                                // A waiting cache hit must not pin otherwise
                                // reclaimable pages needed by active decoders.
                                if (ctx->cacheLen) restartPrefill(ctx);
                                return false;
                            }
                            reservedPages[domain] += needed;
                            return true;
                        };
                        struct ScheduleOrder {
                            int first, second;
                            ResponseContext *context;
                            bool operator<(const ScheduleOrder &other) const {
                                return first != other.first ? first < other.first : second < other.second;
                            }
                        };
                        std::vector<ScheduleOrder> orders;
                        orders.reserve(model->responseContextDict.dicts.size());
                        for (auto &it : model->responseContextDict.dicts) {
                            if (waitingPD.count(it.first)) continue;
                            orders.push_back({-(int)it.second->currentTokens.size(), it.first, it.second});
                        }
                        // Without prefill requests the admission comparator reduces
                        // to pair ordering; avoid a map lookup on every comparison.
                        if (hasPrefillRequests) {
                            // Visit eligible prompts in arrival order even when only one
                            // can run. Tool continuations must not starve shorter prompts.
                            std::sort(orders.begin(), orders.end(), [&](const auto &a, const auto &b) {
                                // dictLocker pins request lifetimes throughout scheduling.
                                // Sort the captured pointers without O(log N) map lookups
                                // for both sides of every comparator invocation.
                                auto *left = a.context;
                                auto *right = b.context;
                                const bool lp = left->NeedsPrefill(), rp = right->NeedsPrefill();
                                if (lp != rp) return lp;
                                if (lp) {
                                    if (managedReplay && recoveringKV && left->replayingKV != right->replayingKV)
                                        return left->replayingKV;
                                    // A completed chunk rejoins behind work that has already
                                    // waited. Original arrival order would let one long prompt
                                    // monopolize its DP quota until every chunk completes.
                                    const auto leftAt = left->prefillOffset ? left->prefillQueuedAt : left->queuedAt;
                                    const auto rightAt = right->prefillOffset ? right->prefillQueuedAt : right->queuedAt;
                                    if (leftAt != rightAt) return leftAt < rightAt;
                                }
                                return a < b;
                            });
                        } else sort(orders.begin(), orders.end());

                        if (trace) trace->Mark("schedule_scan_ms");
                        std::set<int> plannedPrefills;
                        std::map<int, int> plannedTokens;
                        bool deferPrefill = false;
                        bool hasPendingPersistentRestore = false;
                        if (batchPrefill) {
                            inference_trace::DetailRegion previewRegion("prefill_preview");
                            int pendingRequests = 0;
                            for (const auto &order : orders)
                                pendingRequests += !order.context->isEnding && order.context->NeedsPrefill();
                            const auto policy = scheduling.Effective(model->prefillBatchPolicy,
                                                                    activeDecode + pendingRequests);
                            if (activeDecode < std::max(1, policy.minDecodeRequests))
                                decodeBudget.Update(false, 0, false, scheduling.fairnessMs);
                            const bool decodeOnly = decodeBudget.decodeDueMs > 0 && pendingRequests > 0;
                            currentActivate = activeRequests;
                            const int slots = std::max(0, maxBatch - activeRequests);
                            const int requestLimit = policy.maxRequests > 0 ? policy.maxRequests : maxBatch;
                            long long pendingTokens = 0;
                            int candidates = 0, newCandidates = 0;
                            bool capacityLimited = false, batchFull = false;
                            auto oldest = PrefillBatchPolicy::Clock::time_point::max();
                            auto oldestChunk = oldest;
                            std::vector<int> candidatesToAdmit;
                            PrefillBatchQueue prefillQueue;
                            for (int i = 0; i < (int)orders.size(); ++i) {
                                const auto *ctx = orders[i].context;
                                if (!ctx->isEnding && ctx->NeedsPrefill())
                                    prefillQueue.Push(i, model->GetPrefillBatchGroup(ctx));
                            }
                            // Select without pinning KV, including idle/zero-wait admission.
                            // A decode-only slice needs neither this plan nor prefix queries.
                            if (!decodeOnly) {
                                auto previewReserved = reservedPages;
                                std::map<PagedCacheManager *, long long> availablePages;
                                std::map<PagedCacheManager *, DenseIdSet<>> protectedDomains;
                                std::map<PagedCacheManager *, ResidentPrefixManagers> previewManagers;
                                auto previewQueue = prefillQueue;
                                for (int i; (i = previewQueue.Pop()) >= 0;) {
                                    auto *ctx = orders[i].context;
                                    const int group = model->GetPrefillBatchGroup(ctx);
                                    if (ctx->cacheLen + ctx->currentTokens.size() > (size_t)maxTotalLens ||
                                        ctx->cacheLen + ctx->currentTokens.size() > (size_t)maxPromptTokens) continue;
#if defined(FASTLLM_DISK_PREFIX_CACHE)
                                    if (!ctx->prefillOffset && !model->kvMemConfig.enabled) {
                                        model->PreparePersistentPrefixCache(ctx);
                                        if (model->PersistentPrefixRestorePending(ctx)) {
                                            hasPendingPersistentRestore = true;
                                            continue;
                                        }
                                    }
#endif
                                    if (!model->CanAdmitResponseContext(ctx)) continue;
                                    if (candidates >= requestLimit) { batchFull = capacityLimited = true; break; }
                                    if (!ctx->prefillOffset && newCandidates >= slots) {
                                        capacityLimited = true; continue;
                                    }
                                    if (scheduling.chunked && scheduling.balanceDP && groupLoads[group].tokens >=
                                        std::max(1, prefillBatchLimit / prefillGroups)) {
                                        groupLoads[group].capacityLimited = true;
                                        continue;
                                    }
                                    auto *domain = sharedKvPool ? model->GetPagedKVCacheBudgetManager(ctx) : nullptr;
                                    if (sharedKvPool && !availablePages.count(domain)) {
                                        availablePages[domain] = freePagedPages(domain);
                                        protectedDomains[domain].Reset(domain->maxPages);
                                    }
                                    std::vector<int> unreferenced;
                                    const int prefix = ctx->prefillOffset ? 0 : PreviewResidentPrefix(model, ctx,
                                        domain, unreferenced, previewManagers[domain], prefixPreviewExecutor);
                                    int count = (int)ctx->currentTokens.size() - ctx->prefillOffset - prefix;
                                    const bool chunked = scheduling.chunked && ctx->multimodalInput.empty();
                                    const bool single = (!chunked && count > prefillChunk) || !ctx->multimodalInput.empty();
                                    if (chunked) count = std::min(count, scheduledChunk);
                                    if (chunked && scheduling.balanceDP && groupLoads[group].tokens + count >
                                        std::max(1, prefillBatchLimit / prefillGroups)) {
                                        groupLoads[group].capacityLimited = true;
                                        continue;
                                    }
                                    if (candidates && (single || pendingTokens + count > prefillBatchLimit)) {
                                        capacityLimited = true;
                                        if (!scheduling.balanceDP) break;
                                        continue;
                                    }
                                    if (sharedKvPool && !ctx->prefillOffset) {
                                        auto &protectedPages = protectedDomains[domain];
                                        long long pins = 0;
                                        for (int page : unreferenced) pins += !protectedPages.Contains(page);
                                        const long long growth = std::max(0LL, remainingPages(ctx, reserveHorizon(ctx)) - prefix / pageLen);
                                        if (previewReserved[domain] + growth + pins > availablePages[domain]) {
                                            capacityLimited = groupLoads[group].capacityLimited = true;
                                            continue;
                                        }
                                        previewReserved[domain] += growth + pins;
                                        for (int page : unreferenced) protectedPages.Insert(page);
                                    }
                                    candidatesToAdmit.push_back(i);
                                    ++candidates;
                                    newCandidates += ctx->prefillOffset == 0;
                                    const int work = std::min(count, prefillChunk);
                                    previewQueue.AddTokens(work);
                                    pendingTokens += work;
                                    groupLoads[group].tokens += work;
                                    ++groupLoads[group].requests;
                                    oldest = std::min(oldest, ctx->prefillOffset ? ctx->prefillQueuedAt : ctx->queuedAt);
                                    if (ctx->prefillOffset) oldestChunk = std::min(oldestChunk, ctx->prefillQueuedAt);
                                    capacityLimited |= single;
                                    // Release targets decide when to run, not how many ready
                                    // requests fit. Plan through the actual batch budget.
                                    if (single || pendingTokens >= prefillBatchLimit) { batchFull = true; break; }
                                }
                                batchFull |= candidates >= requestLimit ||
                                    (candidates > 0 && newCandidates >= slots) || pendingTokens >= prefillBatchLimit;
                                capacityLimited |= batchFull;
                            }
                            const auto now = PrefillBatchPolicy::Clock::now();
                            // The experimental Qwen4 DP adapter needs both attention owners for
                            // full throughput. Briefly yield the queue lock on an idle server
                            // when the caller explicitly requests a collection window.
                            if (model->model_type == "qwen4_exp" && !activeDecode && candidates == 1 &&
                                !capacityLimited && policy.maxWaitMs > 0 && now < policy.Deadline(oldest)) {
                                model->dictCV.wait_until(dictLocker, policy.Deadline(oldest));
                                continue;
                            }
                            const char *reason = scheduling.balanceDP
                                ? DecidePrefillGroups(policy, groupLoads, batchFull, oldest, now)
                                : policy.Decide(pendingTokens, candidates, activeDecode, capacityLimited, oldest, now);
                            if (scheduling.chunked && oldestChunk != PrefillBatchPolicy::Clock::time_point::max() &&
                                now - oldestChunk >= std::chrono::milliseconds(scheduling.chunkWaitMs)) reason = "chunk_timeout";
                            if (decodeOnly) reason = "decode_budget";
                            deferPrefill = std::strcmp(reason, "wait") == 0 || std::strcmp(reason, "decode_budget") == 0;
                            previewRegion.Stop();
                            if (trace) {
                                trace->prefillDecision = reason;
                                trace->prefillCandidates = candidates;
                                trace->prefillCandidateTokens = pendingTokens;
                                trace->activeDecode = activeDecode;
                                trace->Mark("prefill_preview_ms");
                            }
                            if (!deferPrefill) {
                                pendingTokens = 0;
                                int admitted = 0;
                                std::vector<long long> admittedTokens(prefillGroups, 0);
                                // Restore only selected requests. Restore may find a shorter
                                // prefix than preview, so keep the actual token/page checks
                                // and rollback below; an estimate never authorizes allocation.
                                for (int i : candidatesToAdmit) {
                                    if ((int)plannedPrefills.size() >= requestLimit) break;
                                    const auto &order = orders[i];
                                    auto *ctx = order.context;
                                    if (ctx->cacheLen + ctx->currentTokens.size() > (size_t)maxTotalLens ||
                                        ctx->cacheLen + ctx->currentTokens.size() > (size_t)maxPromptTokens) continue;
#if defined(FASTLLM_DISK_PREFIX_CACHE)
                                    if (!ctx->prefillOffset && !model->kvMemConfig.enabled) {
                                        model->PreparePersistentPrefixCache(ctx);
                                        if (model->PersistentPrefixRestorePending(ctx)) {
                                            hasPendingPersistentRestore = true;
                                            continue;
                                        }
                                    }
#endif
                                    if (!ctx->prefillOffset && (admitted >= slots || !model->CanAdmitResponseContext(ctx))) continue;
                                    if (!ctx->prefillOffset && (modelPageAdmission || model->DeferHistoryCacheRestore()) &&
                                        !restoreSelectedPrefix(ctx)) continue;
                                    ctx->prefillPreview.reset();
                                    int count = (int)ctx->currentTokens.size() - ctx->prefillOffset;
                                    const bool chunked = scheduling.chunked && ctx->multimodalInput.empty();
                                    const bool single = (!chunked && count > prefillChunk) || !ctx->multimodalInput.empty();
                                    if (chunked) count = std::min(count, scheduledChunk);
                                    const int group = model->GetPrefillBatchGroup(ctx);
                                    if (chunked && scheduling.balanceDP && admittedTokens[group] + count >
                                        std::max(1, prefillBatchLimit / prefillGroups)) {
                                        if (!ctx->prefillOffset && ctx->cacheLen) restartPrefill(ctx);
                                        continue;
                                    }
                                    if (!plannedPrefills.empty() && (single || pendingTokens + count > prefillBatchLimit)) {
                                        if (!ctx->prefillOffset && ctx->cacheLen) restartPrefill(ctx);
                                        if (!scheduling.balanceDP) break;
                                        continue;
                                    }
                                    if (!ctx->prefillOffset && sharedKvPool && !reserveSharedRequest(ctx)) continue;
                                    admitted += ctx->prefillOffset == 0;
                                    plannedPrefills.insert(order.second);
                                    plannedTokens[order.second] = count;
                                    admittedTokens[group] += count;
                                    pendingTokens += count;
                                    if (single || pendingTokens >= (scheduling.balanceDP ? prefillBatchLimit : policy.targetTokens)) break;
                                }
                            }
                        }

                        if (trace) trace->Mark("prefix_restore_plan_ms");
                        // PD has already reserved these requests' KV and installed
                        // their positions. A changed batch can start an asynchronous
                        // chain directly from the D-side last prompt tokens.
                        if (tryPipeline && fastDecodeInput && sharedKvPool && (!plannedPrefills.empty() || !waitingPD.empty())) {
                            const auto membership = model->responseContextDict.MembershipStamp();
                            if (model->RunDecodePipeline(dictLocker, maxBatch, maxTotalLens, &genTokens,
                                    &lastRecordTime, &plannedPrefills, &waitingPD)) continue;
                            // Submit can release dictLocker and then decline. Request
                            // selection and KV admission were planned before that unlock.
                            if (membership != model->responseContextDict.MembershipStamp()) {
                                replanEager = true;
                                continue;
                            }
                        }
                        bool requestStorageBlocked = false;
                        for (int isPrompt = hasPrefillRequests || !(batchPrefill || sharedKvPool); isPrompt >= 0; --isPrompt) {
                            int cnt = 0;
                            if (isPrompt && deferPrefill) continue; // Keep decoding while collecting prompts.
                            if (isPrompt == 0 && seqLens.size() > 0) {
                                continue;
                            }
                            int currentMaxLen = 0, admittedNew = 0;

                            for (const auto &order : orders) {
                                const auto it = std::make_pair(order.second, order.context);
                                if (isPrompt && seqLens.size() > 0 && !batchPrefill) {
                                    // TODO: multicuda支持多prompt一起推理
                                    continue;
                                }
                                // Filter phases before counting active caches, so
                                // steady decode does not repeat a prefill scan.
                                if (it.second->isEnding) {
                                    continue;
                                }
                                // PollPD has already installed the prefix and set index=-1.
                                // Keep physical admission in the prefill planner, then consume
                                // the remaining prompt token alongside the other decode rows.
                                const bool pdFirst = fastDecodeInput && it.second->pdPending &&
                                    it.second->curTokens == 0 && it.second->preTokens > 0 &&
                                    it.second->currentTokens.size() == 1 &&
                                    plannedPrefills.count(it.first) && model->SupportsDecodePipeline();
                                const bool pendingPrefill = !pdFirst && ((batchPrefill || growthReserved)
                                    ? it.second->NeedsPrefill() : it.second->preTokens == 0);
                                if (isPrompt && !pendingPrefill) {
                                    continue;
                                }
                                if (!isPrompt && pendingPrefill) {
                                    continue;
                                }
                                if (!isPrompt && !CanBatchUnchunkedInput(seqLens, it.second->currentTokens.size(), prefillChunk)) {
                                    continue;
                                }

                                if (isPrompt) {
                                    if (batchPrefill && !plannedPrefills.count(it.first)) {
                                        // Invalid requests still take the normal error path below.
                                        if (it.second->cacheLen + it.second->currentTokens.size() <= (size_t)maxTotalLens &&
                                            it.second->cacheLen + it.second->currentTokens.size() <= (size_t)maxPromptTokens)
                                            continue;
                                    }
                                }
                                const bool needsSlot = it.second->NeedsPrefill() && !it.second->prefillOffset;
                                if (managedReplay && recoveringKV && needsSlot &&
                                    (activeRequests + admittedNew > 0 || !it.second->replayingKV)) continue;
                                if (needsSlot && activeRequests + admittedNew >= maxBatch) continue;

                                if (it.second->cacheLen + it.second->currentTokens.size() > maxTotalLens ||
                                    it.second->cacheLen + it.second->currentTokens.size() >
                                        (isPrompt ? maxPromptTokens : model->max_positions)) {
                                    it.second->isEnding = true;
                                    it.second->error = ResponseContextErrorPromptTooLong;
                                    continue;
                                }

#if defined(FASTLLM_DISK_PREFIX_CACHE)
                                if (isPrompt && !batchPrefill && !it.second->prefillOffset && !model->kvMemConfig.enabled) {
                                    model->PreparePersistentPrefixCache(it.second);
                                    if (model->PersistentPrefixRestorePending(it.second)) {
                                        hasPendingPersistentRestore = true;
                                        continue;
                                    }
                                }
#endif

                                // The reserve is an admission-control heuristic.  It must not
                                // reject the only pending request forever when the configured
                                // token budget is smaller than the fixed 256-token reserve.
                                // A lone request can still make progress and the decode path
                                // below will stop it when no more KV space is available.
                                if (isPrompt && currentActivate > 0 &&
                                    !fixedKvSlots && !growthReserved &&
                                    lenSum + it.second->currentTokens.size() +
                                        (currentActivate + 1) * 256 > maxTotalLens) {
                                    continue;
                                }

                                if ((isPrompt || needsSlot) && !model->CanAdmitResponseContext(it.second)) {
                                    if (modelPageAdmission) requestStorageBlocked = true;
                                    continue;
                                }
                                if (isPrompt && !batchPrefill && (modelPageAdmission || model->DeferHistoryCacheRestore()) &&
                                    !restoreSelectedPrefix(it.second)) continue;
                                if (isPrompt && !batchPrefill && sharedKvPool &&
                                    !reserveSharedRequest(it.second)) continue;
                                const long long previousLenSum = lenSum;
                                if (!isPrompt) {
                                    if (preallocatedPagedCache) {
                                        if (!reservePagedAppend(it.second->pastKeyValues[model->kvCacheId].first,
                                                                it.second->currentTokens.size())) {
                                            continue;
                                        }
                                    } else if (it.second->pastKeyValues[model->kvCacheId].first.isPagedKVCache) {
                                        if (it.second->pastKeyValues[model->kvCacheId].first.pageLen == it.second->pastKeyValues[model->kvCacheId].first.lastPageLen) {
                                            int sur = it.second->generationConfig.output_token_limit - it.second->curTokens;
                                            int predictLen = 256;
                                            if (sur > 0) {
                                                predictLen = std::min(predictLen, ((sur - 1) / 128 + 1) * 128);
                                            }
                                            if (lenSum + predictLen > limit) {
                                                continue;
                                            }
                                            lenSum += predictLen;
                                        }
                                    } else if (!fixedKvSlots) {
                                        // Fixed host-backed slots are already admitted. Their logical KV
                                        // views have no growable contiguous allocation.
                                        if (it.second->pastKeyValues[model->kvCacheId].first.expansionDims[1] == it.second->pastKeyValues[model->kvCacheId].first.dims[1]) {
                                            int sur = it.second->generationConfig.output_token_limit - it.second->curTokens;
                                            int predictLen = 256;
                                            if (sur > 0) {
                                                predictLen = std::min(predictLen, ((sur - 1) / 128 + 1) * 128);
                                            }
                                            if (lenSum + predictLen > limit) {
                                                continue;
                                            }
                                            lenSum += predictLen;
                                        }
                                    }
                                } else {
                                    if (!batchPrefill && it.second->currentTokens.size() * 2 < currentMaxLen) {
                                        continue;
                                    }
                                    if (preallocatedPagedCache) {
                                        if (!reservePagedAppend(it.second->pastKeyValues[model->kvCacheId].first,
                                                                it.second->currentTokens.size())) {
                                            continue;
                                        }
                                    } else {
                                        lenSum += it.second->currentTokens.size();
                                    }
                                }
                                if ((isPrompt || needsSlot) && !model->TryAdmitResponseContext(it.second)) {
                                    lenSum = previousLenSum;
                                    requestStorageBlocked = true;
                                    continue;
                                }
                                if (isPrompt) {
                                    currentMaxLen = std::max(currentMaxLen, (int)it.second->currentTokens.size());
                                    ++currentActivate;
                                }
                                if (needsSlot) ++admittedNew;

                                const bool scheduledPrefill = isPrompt && batchPrefill && scheduling.chunked && it.second->multimodalInput.empty();
                                const int chunkTokens = scheduledPrefill ? plannedTokens.at(it.first) : 0;
                                generationConfigs.push_back(it.second->generationConfig);
                                if (scheduledPrefill)
                                    generationConfigs.back().prefill_chunk_remaining =
                                        (int)it.second->currentTokens.size() - it.second->prefillOffset - chunkTokens;
                                if (generationConfigs.back().prefill_chunk_remaining <= 0)
                                    model->PrepareToolCallConstraint(it.second, generationConfigs.back());
                                logits.push_back(CreatePendingResultLogits(it.second->generationConfig));

                                SetSamplingHistory(tokensManager, handles.size(),
                                                   generationConfigs.back(), it.second->tokens);
                                handles.push_back(it.first);
                                selectedContexts.push_back(it.second);

                                // A PD handoff leaves one prompt token. Its
                                // imported prefix advances positions, but is
                                // not a local cache hit in usage statistics.
                                const int prefillBase = it.second->pdPending
                                    ? it.second->inputTokens - int(it.second->currentTokens.size())
                                    : it.second->cacheLen;
                                if (scheduledPrefill || it.second->preTokens == 0) {
                                    it.second->intParams["add_special_tokens"] = it.second->cacheLen > 0 ? false : it.second->generationConfig.add_special_tokens;
                                    it.second->intParams["promptLen"] = prefillBase + it.second->currentTokens.size();
                                    it.second->intParams["index"] = 0;
                                } else {
                                    it.second->intParams["index"]++;
                                }
                                if (scheduledPrefill) {
                                    std::vector<float> positions(chunkTokens);
                                    for (int j = 0; j < chunkTokens; ++j) {
                                        ids.push_back(it.second->currentTokens[it.second->prefillOffset + j]);
                                        positions[j] = prefillBase + it.second->prefillOffset + j;
                                    }
                                    seqLens.push_back(chunkTokens);
                                    prefillTokens += chunkTokens;
                                    attentionMasks.push_back(nullptr);
                                    positionIds.push_back(new Data(FLOAT32, {1, chunkTokens}, positions));
                                    ownedPositionIds.push_back(positionIds.back());
                                } else if (scalarPosition && !isPrompt && it.second->multimodalInput.empty() &&
                                    it.second->currentTokens.size() == 1) {
                                    const size_t row = seqLens.size();
                                    decodePositions[row] = (float)it.second->intParams["promptLen"] +
                                        it.second->intParams["index"] - 1;
                                    if (decodePositionIds.size() <= row)
                                        decodePositionIds.emplace_back(FLOAT32, std::vector<int>{1, 1},
                                            DataDevice::CPU, &decodePositions[row]);
                                    ids.push_back((float)it.second->currentTokens[0]);
                                    seqLens.push_back(1);
                                    attentionMasks.push_back(nullptr);
                                    positionIds.push_back(&decodePositionIds[row]);
                                } else {
                                    Data inputIds, attentionMask, curPositionIds;
                                    std::vector<std::vector<float> > tokens;
                                    tokens.resize(1);
                                    for (int i: it.second->currentTokens) {
                                        tokens[0].push_back(i);
                                    }
                                    model->FillLLMInputs(tokens, it.second->intParams, inputIds, attentionMask, curPositionIds);
                                    ToDataType(attentionMask, model->dataType);

                                    seqLens.push_back(inputIds.Count(0));
                                    if (isPrompt) {
                                        prefillTokens += seqLens.back();
                                    }
                                    for (int i = 0; i < inputIds.Count(0); i++) {
                                        ids.push_back(((float *) inputIds.cpuData)[i]);
                                    }
                                    if (attentionMask.dims.size() == 0) {
                                        attentionMasks.push_back(nullptr);
                                    } else {
                                        attentionMasks.push_back(new Data());
                                        attentionMask.ToDevice(DataDevice::CPU);
                                        attentionMasks.back()->CopyFrom(attentionMask);
                                    }
                                    if (curPositionIds.dims.size() == 0) {
                                        positionIds.push_back(nullptr);
                                    } else {
                                        positionIds.push_back(new Data());
                                        ownedPositionIds.push_back(positionIds.back());
                                        positionIds.back()->CopyFrom(curPositionIds);
                                    }
                                }
                                it.second->preTokens += seqLens.back();
                                const size_t row = handles.size() - 1, begin = row * model->block_cnt;
                                const size_t end = begin + model->block_cnt;
                                const auto &cache = it.second->pastKeyValues;
                                if (!reuseBindings || pastKeyValues.size() < end ||
                                    bindingGenerations[row] != it.second->generation ||
                                    pastKeyValues[begin].first != &cache.front().first) {
                                    if (pastKeyValues.size() < end) pastKeyValues.resize(end);
                                    for (int layer = 0; layer < model->block_cnt; ++layer) {
                                        auto &pair = it.second->pastKeyValues[layer];
                                        pastKeyValues[begin + layer] = {&pair.first, &pair.second};
                                    }
                                    if (reuseBindings) bindingGenerations[row] = it.second->generation;
                                }
                                if (isPrompt) {
                                    cnt += scheduledPrefill ? chunkTokens : it.second->currentTokens.size();

                                    if (batchPrefill ? cnt >= prefillBatchLimit || seqLens[0] > prefillChunk : cnt > 1024) {
                                        break;
                                    }
                                    // break;
                                }

                                // Fixed slots and shared physical pools already reserve
                                // decode growth. A logical-length sum would double-count
                                // shared prefixes and serialize a fully admitted batch.
                                if (seqLens.size() >= maxBatch ||
                                    (!fixedKvSlots && !growthReserved && lenSum + seqLens.size() * 128 > limit)) {
                                    break;
                                }
                            }
                        }
                        pastKeyValues.resize(handles.size() * model->block_cnt);
                        tokensManager.units.resize(handles.size());
                        if (trace) trace->Mark("batch_input_build_ms");
                        if (seqLens.size() > 0) {
                            if (trace) {
                                trace->submitted = true;
                                trace->phase = prefillTokens > 0 ? "prefill" : "decode";
                                trace->handles = handles;
                                trace->lengths = seqLens;
                                for (size_t row = 0; row < handles.size(); ++row) {
                                    const Data *position = positionIds[row];
                                    trace->contextBefore.push_back(position && position->dataDevice == DataDevice::CPU &&
                                        position->dataType == FLOAT32 && position->cpuData && position->Count(0) > 0
                                        ? (int)((const float *)position->cpuData)[0] : -1);
                                    trace->cachedPrefix.push_back(model->responseContextDict.dicts.at(handles[row])->cacheLen);
                                }
                            }
                            std::vector <std::pair <Data, Data> > *pastKeyValue1;
                            ResponseContext *singleContext = nullptr;
                            bool isSingleText = false;
                            if (seqLens.size() == 1) {
                                // Capture the selected request while holding dictLocker.
                                // The first map entry may be a different queued or
                                // completed request and can disappear during forward.
                                singleContext = model->responseContextDict.dicts.at(handles[0]);
                                pastKeyValue1 = &singleContext->pastKeyValues;
                                isSingleText = singleContext->multimodalInput.empty();
                            }
                            const uint64_t nativeVisionBeforeNs = singleContext
                                ? singleContext->nativeGeneration.visionElapsedNs : 0;
                            if (prefillTokens > 0 && GetFastllmObservabilityMode() != FastllmObservabilityMode::Off) {
                                for (int h : handles) {
                                    auto itCtx = model->responseContextDict.dicts.find(h);
                                    if (itCtx != model->responseContextDict.dicts.end() && itCtx->second->curTokens == 0) {
                                        BeginRequestPrefillStatus(itCtx->second->requestId,
                                            std::max(0, itCtx->second->inputTokens - itCtx->second->cacheLen));
                                    }
                                }
                            }
                            diagnosticSelect.Finish();
                            if (trace) trace->Mark("batch_finalize_ms");
                            dictLocker.unlock();
                            RequestDiagnosticBatchOperation diagnosticForwardWait(handles, "forward_lock_wait",
                                RequestDiagnosticResource("model.forwardLocker", &forwardLocker).c_str());
                            forwardLocker.lock();
                            diagnosticForwardWait.Finish();
                            RequestDiagnosticBatchOperation diagnosticForward(handles, "native_forward",
                                RequestDiagnosticResource("model.forwardLocker", &forwardLocker).c_str());
                            if (trace) trace->Mark("forward_lock_ms");
#ifdef USE_CUDA
                            if (model->RetainCudaWorkspace()) {
                                FastllmCudaTrimBigBuffer();
                            } else {
                                FastllmCudaClearBigBuffer();
                            }
#endif
                            Data inputIds = Data(DataType::FLOAT32, {1, (int) ids.size()}, ids);
                            std::vector<int> ret;
                            if (trace) trace->Mark("workspace_input_ms");
                            std::chrono::system_clock::time_point profileStartTime;
                            if (printProfile) {
                                profileStartTime = std::chrono::system_clock::now();
                                ClearProfiler();
                            }
                            auto prefillStartTime = std::chrono::steady_clock::now();
                            const uint64_t nativeStepBeginNs = GetFastllmObservabilityMode() == FastllmObservabilityMode::Off
                                ? 0 : FastllmObservationTimestampNs();
                            uint64_t nativeStepEndNs = 0;
                            if (trace) trace->Mark("pre_forward_ms");
#ifdef USE_CUDA
                            try {
#endif
                            std::vector<bool> mediaForward;
                            for (size_t row = 0; row < selectedContexts.size(); ++row) {
                                auto &ctx = *selectedContexts[row];
                                if (ctx.multimodalInput.empty()) continue;
                                if (!prefillTokens && !ctx.replayingKV && seqLens[row] == 1 && positionIds[row] &&
                                    model->PrepareMediaDecode(ctx, *positionIds[row])) continue;
                                if (mediaForward.empty()) mediaForward.resize(selectedContexts.size());
                                mediaForward[row] = true;
                            }
                            if (seqLens.size() > 1) {
                                if (!model->canDoBatchForward || !mediaForward.empty()) {
                                    // Capture request owners under dictLocker above, as
                                    // the single-request and batched paths already do.
                                    // Forward must not block token consumers, new
                                    // requests or cancellation behind GPU/NUMA work.
                                    int offset = 0;
                                    for (int i = 0; i < handles.size(); i++) {
                                        Data inputIdNow;
                                        SplitPrefillInput(inputIds, offset, seqLens[i], inputIdNow);
                                        offset += seqLens[i];
                                        LastTokensManager singleTokens;
                                        singleTokens.units.push_back(tokensManager.units[i]);
                                        if (!mediaForward.empty() && mediaForward[i]) {
                                            std::vector<std::vector<float> *> rowLogits{logits[i]};
                                            ret.push_back(ForwardMediaRequest(model, *selectedContexts[i], inputIdNow,
                                                attentionMasks[i] == nullptr ? Data() : *attentionMasks[i], *positionIds[i],
                                                generationConfigs[i], singleTokens, &rowLogits).at(0));
                                            continue;
                                        }
                                        ret.push_back(model->Forward(inputIdNow,
                                                            attentionMasks[i] == nullptr ? Data() : *attentionMasks[i],
                                                            *positionIds[i],
                                                            selectedContexts[i]->pastKeyValues,
                                                            generationConfigs[i], singleTokens, logits[i]));
                                    }
                                } else {
                                    ret = model->ForwardBatch(seqLens.size(), inputIds, attentionMasks,
                                                            positionIds, seqLens, pastKeyValues, generationConfigs,
                                                            tokensManager, &logits);
                                }
                            } else {
                                int first, part;
                                first = part = model->GetChunkedPrefillSize();
                                int chunkedPrefillToken = -1;
                                if (isSingleText && seqLens[0] > first &&
                                    model->TryForwardChunkedPrefill(
                                        inputIds, attentionMasks[0] == nullptr ? Data() : *attentionMasks[0],
                                        positionIds[0] == nullptr ? Data() : *positionIds[0],
                                        *pastKeyValue1, generationConfigs[0], tokensManager,
                                        logits[0], chunkedPrefillToken)) {
                                    ret = {chunkedPrefillToken};
                                } else if (isSingleText && seqLens[0] > first) {
                                    // A multimodal model owns its chunking and must receive the image payload.
                                    int len = seqLens[0];
                                    if (!pastKeyValue1->empty()) {
                                        model->HintPrefillTokens(&(*pastKeyValue1)[0].first, inputIds, part);
                                    }
                                    for (int st = 0; st < len; ) {
                                        auto chunkStartTime = std::chrono::steady_clock::now();
                                        const uint64_t chunkObsBeginNs = nativeStepBeginNs ? FastllmObservationTimestampNs() : 0;
                                        int curLen = std::min(st == 0 ? first : part, len - st);
                                        Data curInput, curPositionIds;
                                        SplitPrefillInput(inputIds, st, curLen, curInput);
                                        SplitPrefillInput(*positionIds[0], st, curLen, curPositionIds);

                                        ret = std::vector <int> {model->Forward(curInput, Data(), curPositionIds,
                                            *pastKeyValue1, generationConfigs[0], tokensManager, logits[0])};
                                        st += curLen;
                                        if (chunkObsBeginNs && singleContext != nullptr) {
                                            const uint64_t chunkObsEndNs = FastllmObservationTimestampNs();
                                            RecordRequestDiagnosticProgress(singleContext->requestId, chunkObsEndNs);
                                            RecordRequestPrefillStatus(singleContext->requestId, uint64_t(st),
                                                                       chunkObsBeginNs, chunkObsEndNs);
                                        }
                                        if (model->verbose) {
                                            double spend = std::chrono::duration<double>(
                                                std::chrono::steady_clock::now() - chunkStartTime).count();
                                            printf("[Prompt] Long Prefill ... (%d/%d, %d%%). Speed: %.2f tokens / s.\n",
                                                   st, len, st * 100 / len, spend > 0 ? curLen / spend : 0);
                                            fflush(stdout);
                                        }
                                    }
                                } else {
                                    if (!mediaForward.empty()) {
                                        const auto multimodalForwardBegin =
                                            std::chrono::steady_clock::now();
                                        if (prefillTokens > 0) {
                                            FastllmEvent(
                                                "prefill", singleContext->requestId,
                                                "multimodal_forward_begin",
                                                "input_tokens=%d", (int)inputIds.Count(0));
                                        }
                                        ret = ForwardMediaRequest(model, *singleContext, inputIds,
                                                            attentionMasks[0] == nullptr ? Data() : *attentionMasks[0],
                                                            *positionIds[0],
                                                            generationConfigs[0], tokensManager, &logits);
                                        if (prefillTokens > 0) {
                                            FastllmEvent(
                                                "prefill", singleContext->requestId,
                                                "multimodal_forward_end",
                                                "elapsed_ms=%.3f output_rows=%zu",
                                                std::chrono::duration<double, std::milli>(
                                                    std::chrono::steady_clock::now() - multimodalForwardBegin).count(),
                                                ret.size());
                                        }
                                    } else {
                                        if (isSingleText && seqLens[0] >= 64 && !pastKeyValue1->empty()) {
                                            model->HintPrefillTokens(&(*pastKeyValue1)[0].first, inputIds, part);
                                        }
                                        ret = std::vector <int> {model->Forward(inputIds,
                                                                        attentionMasks[0] == nullptr ? Data() : *attentionMasks[0],
                                                                        *positionIds[0],
                                                                        *pastKeyValue1, generationConfigs[0], tokensManager, logits[0])};
                                    }
                                }
                            }
                            nativeStepEndNs = nativeStepBeginNs ? FastllmObservationTimestampNs() : 0;
                            decodeBudget.Update(prefillTokens > 0, std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - prefillStartTime).count(),
                                activeDecode >= std::max(1, model->prefillBatchPolicy.minDecodeRequests), scheduling.fairnessMs);
                            if (trace) trace->Mark("forward_dispatch_ms");
                            if (model->verbose && prefillTokens > 0) {
                                double spend = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - prefillStartTime).count();
                                printf("[Prompt] %d Tokens. Time: %.3f s. Speed: %.2f tokens / s. Batch: %d.\n",
                                       prefillTokens, spend, spend > 0 ? prefillTokens / spend : 0, (int)seqLens.size());
                                fflush(stdout);
                            }
                            if (printProfile) {
                                PrintLoopProfile("old", seqLens, (int)ret.size(), profileStartTime);
                            }
                            diagnosticForward.Finish();
                            if (trace) trace->Mark("legacy_forward_log_ms");
#ifdef USE_CUDA
                            } catch (const CudaWorkspaceExhausted &error) {
                                if (trace) trace->failed = true;
                                forwardLocker.unlock();
                                if (!dictLocker.owns_lock()) dictLocker.lock();
                                fprintf(stderr, "[Fastllm] %s\n", error.what());
                                // A peer can reject a grant after prefix COW or snapshot retention.
                                // Forward may already have touched private state, but has not
                                // published tokens. Rebuild affected rows from committed history.
                                const bool retryPages = managedReplay && dynamic_cast<const PagedKVExhausted *>(&error) &&
                                    std::all_of(selectedContexts.begin(), selectedContexts.end(), canReplay) &&
                                    (handles.size() > 1 || std::any_of(model->responseContextDict.dicts.begin(),
                                        model->responseContextDict.dicts.end(), [&](const auto &entry) {
                                            return entry.first != handles.front() && !entry.second->isEnding &&
                                                (!entry.second->NeedsPrefill() || entry.second->prefillOffset);
                                        }));
                                for (int handle : handles) {
                                    auto *context = model->responseContextDict.GetHandle(handle);
                                    if (context) {
                                        if (retryPages) {
                                            retractForReplay(context);
                                            continue;
                                        }
                                        context->isEnding = true;
                                        context->error = ResponseContextErrorPromptTooLong;
                                    }
                                }
                                model->NotifyResponseReady();
                                ReleasePendingResultLogits(logits);
                                for (auto *mask : attentionMasks) delete mask;
                                for (auto *position : ownedPositionIds) delete position;
                                continue;
                            }
#endif
                            forwardLocker.unlock();
                            RequestDiagnosticBatchOperation diagnosticPublishWait(handles, "scheduler_publish_dict_lock_wait",
                                RequestDiagnosticResource("model.dictLocker", &model->dictLocker).c_str());
                            dictLocker.lock();
                            diagnosticPublishWait.Finish();
                            if (trace) trace->Mark("result_lock_ms");

                            if (model->verbose) {
                                auto nowTime = std::chrono::system_clock::now();
                                if (prefillTokens > 0) {
                                    lastRecordTime = nowTime;
                                    genTokens = 0;
                                } else {
                                    genTokens += seqLens.size();
                                }
                                float spend = GetSpan(lastRecordTime, nowTime);
                                if (spend > 1) {
                                    int alive = 0, pending = 0;
                                    long long aliveLen = 0;
                                    for (auto &it: model->responseContextDict.dicts) {
                                        if (it.second->isEnding) {
                                            continue;
                                        }
                                        if (!it.second->NeedsPrefill() || it.second->prefillOffset > 0) {
                                            alive++;
                                            aliveLen += allocatedTokens(it.second->pastKeyValues[model->kvCacheId].first);
                                        } else {
                                            pending++;
                                        }
                                    }
                                    printf("[Decode] alive = %d, pending = %d, contextLen = %lld, Speed: %f tokens / s.\n", alive, pending, aliveLen, (float)genTokens / spend);
                                    fflush(stdout);
                                    lastRecordTime = nowTime;
                                    genTokens = 0;
                                }
                            }

                            if (trace) trace->Mark("legacy_decode_log_ms");
                            inference_trace::DetailRegion postRegion("postprocess");
                            const bool haveSuffixes = !prefillTokens && model->TakeVerifiedSuffixes(
                                selectedContexts, ret, maxTotalLens, verifiedSuffixes);
                            if (detail) detail->Count("requests", handles.size());
                            for (int i = 0; i < handles.size(); i++) {
                                inference_trace::DetailSpan tokenTrace("lookup", detail);
                                auto &it = *model->responseContextDict.dicts.find(handles[i]);
                                const bool nativePrompt = it.second->curTokens == 0;
                                const uint64_t visionDeltaNs = (singleContext == it.second)
                                    ? (it.second->nativeGeneration.visionElapsedNs - nativeVisionBeforeNs) : 0;
                                tokenTrace.Next("stop_check_and_record");
                                if (generationConfigs[i].prefill_chunk_remaining > 0) {
                                    it.second->prefillOffset += seqLens[i];
                                    it.second->prefillQueuedAt = PrefillBatchPolicy::Clock::now();
                                    RecordRequestNativeStep(it.second, true, true, seqLens[i],
                                                            nativeStepBeginNs, nativeStepEndNs, visionDeltaNs);
                                    ReportRequestProgress(it.second, "prefill", false);
                                    continue; // No sampling, output, EOS, grammar or output-limit update.
                                }
                                it.second->prefillOffset = 0;
                                it.second->replayingKV = false;
                                int curRet = ret[i];
                                size_t suffixIndex = 0;
                                bool commitPrompt = nativePrompt;
                                do {
                                    tokenTrace.Next("token_state_and_queue");
                                    if (model->CommitGeneratedToken(*it.second, curRet, maxTotalLens)) {
                                        QueueGeneratedResultLogits(it.second, logits, i);
                                        RecordRequestNativeCommit(it.second, commitPrompt);
                                        commitPrompt = false;
                                    }
                                    if (it.second->isEnding) break;
                                    if (haveSuffixes) {
                                        if (suffixIndex == verifiedSuffixes[i].size()) break;
                                        curRet = verifiedSuffixes[i][suffixIndex++];
                                    } else if (!model->PopPendingResponseToken(it.second, curRet, curRet)) break;
                                    ++it.second->intParams["index"];
                                    ++it.second->preTokens;
                                    if (model->verbose) ++genTokens;
                                } while (true);
                                RecordRequestNativeStep(it.second, nativePrompt, false, nativePrompt ? seqLens[i] : 0,
                                                        nativeStepBeginNs, nativeStepEndNs, visionDeltaNs);
                                ReportRequestProgress(it.second, nativePrompt ? "prefill" : "decode", it.second->isEnding);
                            }
                            {
                                inference_trace::DetailSpan notifyTrace("notify_consumers", detail);
                                model->NotifyResponseReady();
                            }
                            {
                                inference_trace::DetailSpan logitsTrace("release_logits", detail);
                                ReleasePendingResultLogits(logits);
                            }
                            postRegion.Stop();
                            if (trace) trace->Mark("postprocess_ms");
                        } else {
                            if (requestStorageBlocked || hasPendingPersistentRestore) {
                                // A retained slot may be released by an output
                                // consumer or another owner, or an async SSD
                                // prefix restore may still be in flight. Retry
                                // without terminating an unrelated active request.
                                model->dictCV.wait_for(dictLocker, std::chrono::milliseconds(10));
                                continue;
                            }
                            // Finished requests keep their pages until the
                            // caller drains their output and removes them.
                            // Wait for that release instead of terminating a
                            // live request which could then fit in the pool.
                            if (preallocatedPagedCache && std::any_of(
                                    model->responseContextDict.dicts.begin(),
                                    model->responseContextDict.dicts.end(),
                                    [&](const auto &entry) {
                                        return entry.second->isEnding && allocatedTokens(
                                            entry.second->pastKeyValues[model->kvCacheId].first) > 0;
                                    })) {
                                diagnosticSelect.Finish();
                                RequestDiagnosticBatchOperation diagnosticWait(RequestDiagnosticHandlesForModel(model),
                                    "scheduler_kv_release_wait", "model.dictCV");
                                if (!waitingPD.empty() || pendingReceivers) model->dictCV.wait_for(dictLocker, std::chrono::milliseconds(10));
                                else model->dictCV.wait(dictLocker);
                                continue;
                            }
                            long long maxLen = 0;
                            int select = -1;
                            for (auto &it: model->responseContextDict.dicts) {
                                if (it.second->isEnding) continue;
                                const auto used = allocatedTokens(it.second->pastKeyValues[model->kvCacheId].first);
                                if (used > maxLen) {
                                    maxLen = used;
                                    select = it.first;
                                }
                            }
                            if (select != -1) {
                                model->responseContextDict.dicts[select]->isEnding = true;
                                continue;
                            }
                        }

                        for (int i = 0; i < attentionMasks.size(); i++) {
                            delete attentionMasks[i];
                        }
                        for (Data *position : ownedPositionIds) delete position;
                        if (trace) trace->Mark("cleanup_ms");

                        if (seqLens.size() == 0) {
                            diagnosticSelect.Finish();
                            RequestDiagnosticBatchOperation diagnosticWait(RequestDiagnosticHandlesForModel(model),
                                "scheduler_condition_wait", "model.dictCV");
                            if (!waitingPD.empty() || pendingReceivers || hasPendingPersistentRestore) model->dictCV.wait_for(dictLocker, std::chrono::milliseconds(10));
                            else model->dictCV.wait(dictLocker);
                        }
                    }
                }, this);
                    } // end of else (old engine)
                }
            }
        }
        mainLoopLocker.unlock();

        dictLocker.lock();
        int handleId = responseContextDict.CreateHandle();
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        BindRequestDiagnosticModel(uint64_t(handleId), this);
        context->Init(this->block_cnt, this->dataType, this->kvCacheDataType);
        context->requestMetadata = metadata;
        context->inputTokens = (int)inputTokens.size();
        context->currentTokens = inputTokens;
        context->allTokens = inputTokens;
        context->prefillRemain = (int)inputTokens.size();
        context->generationConfig = generationConfig;
        context->multimodalInput = multimodalInput;
        context->tokens = LastTokensUnit(generationConfig.last_n);

        // A restored text prefix can bypass the multimodal prefill path, while
        // a restored media prefix may belong to different images with the same
        // placeholder tokens. Keep request-local KV reuse, but do not restore
        // cross-request token-only caches for multimodal prompts.
        bool allowHistoryCache = context->multimodalInput.empty() && !IsPDDecode();
        bool restoredNativeHistory = !IsPDDecode() && !ManagesPagedKVAdmission() && !this->DeferHistoryCacheRestore() &&
            (allowHistoryCache ? this->TryRestoreRequestHistory(context) :
                                 this->TryRestoreMultimodalHistoryCache(context));

        auto cache = !allowHistoryCache || restoredNativeHistory || !this->UseGenericHistoryCache() ?
                     std::make_pair((PastKVCacheMemory*)nullptr, 0) :
                     pastKVCacheManager.Get(inputTokens);
        if (cache.first != nullptr && cache.second > 0) {
            int len = cache.second;

            forwardLocker.lock();
            for (int i = 0; i < this->block_cnt; i++) {
                if (cache.first->kv[i].first.isLinearAttention) {
                    context->pastKeyValues[i].first.CopyFrom(cache.first->kv[i].first);
                    context->pastKeyValues[i].second.CopyFrom(cache.first->kv[i].second);
                } else {
                    Split(cache.first->kv[i].first, 1, 0, len, context->pastKeyValues[i].first);
                    Split(cache.first->kv[i].second, 1, 0, len, context->pastKeyValues[i].second);
                    auto kdims = context->pastKeyValues[i].first.dims, vdims = context->pastKeyValues[i].second.dims;
                    kdims[1] = ((kdims[1] - 1) / 128 + 1) * 128;
                    vdims[1] = ((vdims[1] - 1) / 128 + 1) * 128;
                    context->pastKeyValues[i].first.Expansion(kdims);
                    context->pastKeyValues[i].second.Expansion(vdims);
                    // context->pastKeyValues[i].first.CopyFrom(cache.first->kv[i].first);
                    // context->pastKeyValues[i].second.CopyFrom(cache.first->kv[i].second);
                }
            }
            forwardLocker.unlock();
            context->currentTokens.erase(context->currentTokens.begin(), context->currentTokens.begin() + len);
            context->cacheLen = len;
        }

        this->OnResponseContextCreated(context);

        try { BeginPD(context); }
        catch (const std::exception &error) {
            std::cerr << "[FastKV PD] request rejected: " << error.what() << std::endl;
            context->error = ResponseContextErrorRuntime;
            context->isEnding = true;
        }

        dictLocker.unlock();
        // Scheduler and token consumers share this condition variable. A
        // single notification can wake only a consumer and strand new work.
        NotifyResponseReady();
        return handleId;
    }

    bool basellm::CanFetchResponse(int handleId) {
        RequestDiagnosticOperation diagnosticCall(uint64_t(handleId), "api_poll_call", "model.dictLocker_or_output_queue");
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        if (context == nullptr) {
            return true;
        } else {
            return (context->resultTokenQueue.size() > 0 || context->isEnding);
        }
    }

    static void CopyResponseStatistics(const ResponseContext &context, int *statistics) {
        int inputTokens = std::max(0, context.inputTokens);
        const int cached = context.pdCachedInputTokens >= 0 ? context.pdCachedInputTokens :
                           (context.originalCachedInputTokens >= 0 ? context.originalCachedInputTokens : context.cacheLen);
        statistics[0] = std::min(inputTokens, std::max(0, cached));
        statistics[1] = inputTokens - statistics[0];
        statistics[2] = std::max(0, context.curTokens);
    }

    bool basellm::GetResponseStatistics(int handleId, int &cachedInputTokens,
                                        int &missedInputTokens, int &outputTokens) {
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        cachedInputTokens = 0;
        missedInputTokens = 0;
        outputTokens = 0;
        if (context == nullptr) {
            return false;
        }

        int statistics[3];
        CopyResponseStatistics(*context, statistics);
        cachedInputTokens = statistics[0];
        missedInputTokens = statistics[1];
        outputTokens = statistics[2];
        return true;
    }

    bool basellm::GetResponseObservation(int handleId, ResponseObservation &observation) {
        RequestDiagnosticOperation diagnosticCall(uint64_t(handleId), "api_observation_call", "model.dictLocker_or_output_queue");
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        observation = ResponseObservation{};
        if (context == nullptr) return false;
        observation.nativeHandle = context->requestId;
        const int inputTokens = std::max(0, context->inputTokens);
        observation.cachedInputTokens = std::min(inputTokens, std::max(0, context->cacheLen));
        observation.missedInputTokens = inputTokens - observation.cachedInputTokens;
        observation.outputTokens = std::max(0, context->curTokens);
        observation.cacheSegments = context->cacheSegments;
        return true;
    }

    void basellm::AbortResponse(int handleId) {
        AbortResponse(handleId, 0);
    }

    void basellm::AbortResponse(int handleId, uint64_t generation) {
        {
            RequestDiagnosticOperation diagnosticCall(uint64_t(handleId), "api_abort_call", "model.dictLocker_or_output_queue");
            std::lock_guard<std::mutex> lock(dictLocker);
            ResponseContext *context = responseContextDict.GetHandle(handleId);
            if (!context || (generation && context->generation != generation)) return;
            context->isAbort.store(true, std::memory_order_release);
            if (context->pagedPageOwnerLease) {
                context->pagedPageOwnerLease->cancelled.store(
                    true, std::memory_order_release);
            }
        }
        NotifyResponseReady();
    }

    uint64_t basellm::GetResponseGeneration(int handleId) {
        std::lock_guard<std::mutex> lock(dictLocker);
        const auto *context = responseContextDict.GetHandle(handleId);
        return context ? context->generation : 0;
    }

    void basellm::WakeResponseOutput() {
        {
            std::lock_guard<std::mutex> lock(responseOutputMutex);
            ++responseOutputVersion;
        }
        responseOutputCV.notify_all();
    }

    void basellm::NotifyResponseReady() {
        // Preserve the scheduler and old blocking readers' notification semantics.
        dictCV.notify_all();
        WakeResponseOutput();
    }

    int basellm::FetchResponses(const int *handles, const uint64_t *generations, int requests,
                               int maxTokensPerRequest, int *tokens, int tokenCapacity,
                               int *records, int recordCapacity, int timeoutMs, uint64_t &version) {
        if (requests < 0 || maxTokensPerRequest <= 0 || tokenCapacity < 0 || recordCapacity < 0 ||
            (requests && (!handles || !generations)) || (tokenCapacity && !tokens) ||
            (recordCapacity && !records)) return -2;
        int written = 0, used = 0;
        bool retired = false;
        {
            std::lock_guard<std::mutex> lock(dictLocker);
            if (isFree) return -1;
            for (int i = 0; i < requests && written < recordCapacity; ++i) {
                auto *context = responseContextDict.GetHandle(handles[i]);
                int statistics[3] = {-1, -1, -1};
                int status = 0, count = 0, offset = used;
                if (!context || !generations[i] || context->generation != generations[i] || context->isAbort) {
                    status = -1;
                } else {
                    CopyResponseStatistics(*context, statistics);
                    while (!context->resultTokenQueue.empty() &&
                           count < maxTokensPerRequest && used < tokenCapacity) {
                        tokens[used++] = context->resultTokenQueue.front();
                        context->resultTokenQueue.pop();
                        ++count;
                    }
                    if (context->resultTokenQueue.empty() && context->isEnding) {
                        const auto error = context->error;
                        status = error == ResponseContextErrorPromptTooLong ? -2 :
                            error == ResponseContextErrorCapacityUnavailable ? -3 :
                            error == ResponseContextErrorRuntime ? -5 : -1;
                        RemoveResponseContext(handles[i]);
                        retired = true;
                    }
                }
                if (count || status) {
                    int *record = records + written++ * 7;
                    record[0] = i; record[1] = offset; record[2] = count; record[3] = status;
                    std::copy(statistics, statistics + 3, record + 4);
                }
            }
        }
        if (retired) NotifyResponseReady();
        // Never hold the output mutex while acquiring dictLocker. A persistent version also
        // catches a Python registration/cancel/credit wake before this call starts waiting.
        std::unique_lock<std::mutex> lock(responseOutputMutex);
        if (!written && timeoutMs > 0 && responseOutputVersion == version) {
            responseOutputCV.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                [&] { return responseOutputVersion != version; });
        }
        version = responseOutputVersion;
        return written;
    }

    int basellm::FetchResponseTokens(int handleId) {
        RequestDiagnosticOperation diagnosticCall(uint64_t(handleId), "api_fetch_call", "model.dictLocker_or_output_queue");
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        if (context == nullptr) {
            return -1;
        } else {
            const uint64_t generation = context->generation;
            while (true) {
                context = responseContextDict.GetHandle(handleId);
                if (context == nullptr || context->isAbort) return -1;
                if (context->resultTokenQueue.size() > 0) {
                    int ret = context->resultTokenQueue.front();
                    context->resultTokenQueue.pop();
                    return ret;
                } else {
                    if (context->isEnding) {
                        ResponseContextError err = context->error;
                        RemoveResponseContext(handleId);
                        dictLocker.unlock();
                        NotifyResponseReady();
                        if (err == ResponseContextErrorPromptTooLong) {
                            return -2;
                        }
                        if (err == ResponseContextErrorCapacityUnavailable) {
                            return -3;
                        }
                        if (err == ResponseContextErrorRuntime) return -5;
                        return -1;
                    }
                }
                dictCV.wait_for(dictLocker, std::chrono::seconds(1));
                context = responseContextDict.GetHandle(handleId);
                if (!context || context->generation != generation) return -1;
            }
        }
    }

    int basellm::FetchResponseTokensBatch(int handleId, int *output,
                                          int maxTokens) {
        return FetchResponseTokensBatch(handleId, output, maxTokens, nullptr);
    }

    int basellm::FetchResponseTokensBatch(int handleId, int *output,
                                          int maxTokens, int *statistics) {
        if (statistics != nullptr) {
            std::fill(statistics, statistics + 3, -1);
        }
        if (output == nullptr || maxTokens <= 0) {
            return 0;
        }
        RequestDiagnosticOperation diagnosticCall(uint64_t(handleId), "api_fetch_batch_call", "model.dictLocker_or_output_queue");
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        if (context == nullptr) {
            return -1;
        }
        const uint64_t generation = context->generation;
        while (true) {
            if (context->isAbort) return -1;
            if (statistics != nullptr) {
                CopyResponseStatistics(*context, statistics);
            }
            if (!context->resultTokenQueue.empty()) {
                int count = 0;
                while (count < maxTokens &&
                       !context->resultTokenQueue.empty()) {
                    output[count++] = context->resultTokenQueue.front();
                    context->resultTokenQueue.pop();
                }
                return count;
            }
            if (context->isEnding) {
                ResponseContextError err = context->error;
                RemoveResponseContext(handleId);
                dictLocker.unlock();
                NotifyResponseReady();
                if (err == ResponseContextErrorPromptTooLong) return -2;
                if (err == ResponseContextErrorCapacityUnavailable) return -3;
                if (err == ResponseContextErrorRuntime) return -5;
                return -1;
            }
            // The async Python server used to pair CanFetchResponse() with a
            // zero-sleep polling loop here.  During a long CUDA graph replay
            // that loop continuously reacquired dictLocker and delayed the
            // scheduler precisely when it wanted to publish the accepted
            // speculative block.  Wait for the scheduler notification instead.
            // The bounded timeout preserves the server's periodic prefill
            // keepalive even if a legacy scheduler misses a notification.
            RequestDiagnosticOperation diagnosticWait(uint64_t(handleId),
                "api_output_condition_wait", "model.dictCV");
            const auto status = dictCV.wait_for(dictLocker, std::chrono::seconds(1));
            diagnosticWait.Finish();
            context = responseContextDict.GetHandle(handleId);
            if (context == nullptr || context->generation != generation) {
                return -1;
            }
            if (status == std::cv_status::timeout) return 0;
        }
    }

    int basellm::FetchResponseLogits(int handleId, std::vector<float> &logits) {
        RequestDiagnosticOperation diagnosticCall(uint64_t(handleId), "api_fetch_logits_call", "model.dictLocker_or_output_queue");
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        if (context == nullptr) {
            return -1;
        } else {
            const uint64_t generation = context->generation;
            while (true) {
                context = responseContextDict.GetHandle(handleId);
                if (context == nullptr || context->isAbort) return -1;
                if (context->resultTokenQueue.size() > 0) {
                    int ret = context->resultTokenQueue.front();
                    context->resultTokenQueue.pop();
                    if (!context->resultLogits.empty()) {
                        logits = *context->resultLogits.front();
                        delete context->resultLogits.front();
                        context->resultLogits.pop();
                    }
                    return ret;
                } else {
                    if (context->isEnding) {
                        RemoveResponseContext(handleId);
                        dictLocker.unlock();
                        NotifyResponseReady();
                        return -1;
                    }
                }
                dictCV.wait_for(dictLocker, std::chrono::seconds(1));
                context = responseContextDict.GetHandle(handleId);
                if (!context || context->generation != generation) return -1;
            }
        }
    }

    void basellm::AddPromptCache(const std::vector <int> &inputTokens) {
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        auto cache = pastKVCacheManager.Get(inputTokens);
        if (cache.first != nullptr && cache.first->inputToken.size() == inputTokens.size()) {
            return;
        }
        Data inputIds, attentionMask, positionIds;
        std::vector<std::pair<Data, Data> > pastKeyValues;
        for (int i = 0; i < block_cnt; i++) {
            pastKeyValues.push_back(std::make_pair(Data(this->kvCacheDataType), Data(this->kvCacheDataType)));
            pastKeyValues.back().first.SetKVCache();
            pastKeyValues.back().second.SetKVCache();
        }

        int promptLen = inputTokens.size(), index = 0;
        int add_special_tokens = false;
        std::vector <std::vector <float> > fInputTokens;
        fInputTokens.resize(1);
        for (int i = 0; i < inputTokens.size(); i++) {
            fInputTokens[0].push_back(inputTokens[i]);
        }
        FillLLMInputs(fInputTokens, {{"promptLen", promptLen}, {"index", index}, {"add_special_tokens", add_special_tokens}},
                      inputIds, attentionMask, positionIds);
        ToDataType(attentionMask, this->dataType);
        int ret = Forward(inputIds, attentionMask, positionIds, pastKeyValues);
        pastKVCacheManager.Record(inputTokens, inputTokens.size(), &pastKeyValues);
    }

    bool basellm::NeedAttentionMask(int qlen, int klen) {
        return true;
    }

    // 根据输入的tokens生成LLM推理的输入
    void basellm::FillLLMInputs(std::vector <std::vector <float> > &inputTokens,
                               const std::map <std::string, int> &params,
                               Data &inputIds, Data &attentionMask, Data &positionIds) {
        inputIds.ToDevice(DataDevice::CPU);
        attentionMask.ToDevice(DataDevice::CPU);
        positionIds.ToDevice(DataDevice::CPU);

        int index = params.find("index")->second;
        int promptLen = params.find("promptLen")->second;

        if (inputTokens[0].size() > 1) {
            int seqLen = inputTokens[0].size();
            std::vector <float> vpids = std::vector <float> (seqLen, 0);
            for (int i = 0; i < seqLen; i++) {
                vpids[i] = promptLen - seqLen + i;
            }
            inputIds.CopyFrom(Data(DataType::FLOAT32, {1, seqLen}, inputTokens[0]));
            positionIds.CopyFrom(Data(DataType::FLOAT32, {1, seqLen}, vpids));

            if (NeedAttentionMask(seqLen, promptLen)) {
                std::vector <float> vmask = std::vector <float> (seqLen * promptLen, 0);
                for (int i = 0; i < seqLen; i++) {
                    vpids[i] = promptLen - seqLen + i;
                    for (int j = i + 1; j < seqLen; j++) {
                        vmask[i * promptLen + (promptLen - seqLen + j)] = 1;
                    }
                }
                attentionMask.CopyFrom(Data(DataType::FLOAT32, {seqLen, promptLen}, vmask));
            } else {
                attentionMask = Data();
            }
        } else {
            inputIds.CopyFrom(Data(DataType::FLOAT32, {1, 1}, inputTokens[0]));
            attentionMask = Data();
            positionIds.CopyFrom(Data(DataType::FLOAT32, {1, 1}, {(float) promptLen + index - 1}));
        }
    }

    // 根据输入的tokens生成LLM推理的输入
    void basellm::FillLLMInputsBatch(std::vector<std::vector<float>> &inputTokens,
                                     const std::vector<std::map<std::string, int>> &params, fastllm::Data &inputIds,
                                     fastllm::Data &attentionMask, fastllm::Data &positionIds) {
        inputIds.ToDevice(DataDevice::CPU);
        attentionMask.ToDevice(DataDevice::CPU);
        positionIds.ToDevice(DataDevice::CPU);

        int batch = inputTokens.size();
        int index = params[0].find("index")->second;
        if (index == 0) {
            std::vector <int> seqLens;
            seqLens.resize(batch);
            int maxLen = 0;
            for (int i = 0; i < batch; i++) {
                maxLen = std::max(maxLen, (int)inputTokens[i].size());
                seqLens[i] = (int)inputTokens[i].size();
            }

            std::vector <float> ids = std::vector <float> (batch * maxLen, 0);
            std::vector <float> vpids = std::vector <float> (batch * maxLen, 0);
            std::vector <float> vmask = std::vector <float> (batch * maxLen * maxLen, 0);
            for (int i = 0; i < batch; i++) {
                auto &tokens = inputTokens[i];
                int len = tokens.size(), base = maxLen - len;
                for (int j = 0; j < len; j++) {
                    ids[i * maxLen + base + j] = tokens[j];
                }
                for (int j = 0; j < len; j++) {
                    vpids[i * maxLen + base + j] = j;
                }

                std::fill(vmask.data() + i * maxLen * maxLen,
                        vmask.data() + i * maxLen * maxLen + (maxLen - len) * maxLen, 1.0);
                for (int j = maxLen - len; j < maxLen; j++) {
                    std::fill(vmask.data() + i * maxLen * maxLen + j * maxLen,
                            vmask.data() + i * maxLen * maxLen + j * maxLen + maxLen - len, 1.0);
                }
                for (int j = 0; j < len; j++) {
                    for (int k = j + 1; k < len; k++) {
                        vmask[i * maxLen * maxLen + (base + j) * maxLen + base + k] = 1;
                    }
                }
            }

            inputIds.CopyFrom(Data(DataType::FLOAT32, {batch, maxLen}, ids));
            attentionMask.CopyFrom(Data(DataType::FLOAT32, {batch, maxLen, maxLen}, vmask));
            positionIds.CopyFrom(Data(DataType::FLOAT32, {batch, maxLen}, vpids));
        } else {
            std::vector <float> pids = std::vector <float> (batch);
            std::vector <float> fret;
            for (int i = 0; i < batch; i++) {
                fret.push_back(inputTokens[i][0]);
            }
            int maxLen = 0;
            for (int i = 0; i < batch; i++) {
                int promptLen = params[i].find("promptLen")->second;
                maxLen = std::max(promptLen, maxLen);
                pids[i] = promptLen + index - 1;
            }
            maxLen += index;
            std::vector <float> vmasks = std::vector <float> (batch * maxLen, 0.0f);
            for (int i = 0; i < batch; i++) {
                int curLen = params[i].find("promptLen")->second + index;
                for (int j = 0; j < maxLen - curLen; j++) {
                    vmasks[i * maxLen + j] = 1.0f;
                }
            }

            inputIds.CopyFrom(Data(DataType::FLOAT32, {batch, 1}, fret));
            attentionMask.CopyFrom(Data(DataType::FLOAT32, {batch, 1, maxLen}, vmasks));
            positionIds.CopyFrom(Data(DataType::FLOAT32, {batch, 1}, pids));
        }
    }

    void basellm::SetAdapter(const std::string &name) {
        if (weight.peftDict.find(name) == weight.peftDict.end()) {
            ErrorInFastLLM("Can`t find adapter name: " + name);
        }
        adapterName = name;
    }

    void basellm::DisableAdapter() {
        adapterName = "";
    }

    bool basellm::SetSaveHistoryChat(bool save) {
        this->saveHistoryChat = save;
            return true;
    }

    void basellm::SetMoeExperts(int experts) {
        this->num_experts_per_tok = std::max(1, experts - this->n_shared_experts);
        return;
    }

    void basellm::SetChunkedPrefillSize(int size) {
        this->chunkedPrefillSize = size;
    }

    int basellm::GetChunkedPrefillSize() {
        if (kvMemConfig.enabled) return kvMemConfig.prefillTokens;
        if (this->chunkedPrefillSize >= 0) {
            return this->chunkedPrefillSize;
        }
        return this->defaultChunkedPrefillSize;
    }

    int basellm::GetBatchedPrefillTokenLimit() {
        if (SupportsPrefillBatching() && prefillBatchPolicy.targetTokens > 0)
            // KVMem can use smaller per-request chunks than the explicitly
            // configured aggregate prefill budget. Keep the release target
            // independent of that hard budget, as in ordinary chunked prefill.
            return std::max({GetChunkedPrefillSize(), chunkedPrefillSize, prefillBatchPolicy.targetTokens});
        return this->GetChunkedPrefillSize();
    }

    bool basellm::SetKVAdmissionReserve(int tokens) {
        std::lock_guard<std::mutex> lock(mainLoopLocker);
        if (mainLoop || tokens < 0) return false;
        kvAdmissionReserve = tokens;
        return true;
    }

    void basellm::ReleaseKVForReplay(ResponseContext *context) {
        for (auto &kv : context->pastKeyValues) {
            ReleasePagedCachePages(kv.first, true);
            ReleasePagedCachePages(kv.second, true);
        }
    }

    bool basellm::SetPrefillScheduling(bool balanceDP, int adaptiveRequests, bool chunked,
                                       int chunkWaitMs, int fairnessMs) {
        std::lock_guard<std::mutex> lock(mainLoopLocker);
        if (mainLoop || prefillBatchPolicy.targetTokens <= 0 || adaptiveRequests < 0 ||
            chunkWaitMs < 0 || fairnessMs < 0 || (!chunked && (chunkWaitMs || fairnessMs)) ||
            (chunked && (!SupportsChunkedPrefillScheduling() || GetChunkedPrefillSize() <= 0))) return false;
        prefillScheduling = {balanceDP, chunked, adaptiveRequests, chunkWaitMs, fairnessMs};
        return true;
    }

    bool basellm::SetPrefillBatching(int targetTokens, int maxWaitMs, int targetRequests,
                                    int maxRequests, int minDecodeRequests) {
        std::lock_guard<std::mutex> lock(mainLoopLocker);
        if (mainLoop != nullptr || targetTokens < 0 || maxWaitMs < 0 || targetRequests < 0 ||
            maxRequests < 0 || minDecodeRequests < 0 ||
            ((maxWaitMs > 0 || targetRequests > 0 || maxRequests > 0 || minDecodeRequests > 0) && targetTokens == 0) ||
            (maxRequests > 0 && targetRequests > maxRequests) ||
            (targetTokens > 0 && !SupportsPrefillBatching())) return false;
        prefillBatchPolicy = {targetTokens, maxWaitMs, targetRequests, maxRequests, minDecodeRequests};
        if (targetTokens == 0) prefillScheduling = {};
        return true;
    }

    void basellm::SetDataType(DataType dataType) {
        if (dataType == DataType::FLOAT32) {

        } else if (dataType == DataType::FLOAT16) {
            AssertInFastLLM(this->use_new_engine ||
                            this->model_struct == "chatglm" ||
                            this->model_struct == "llama" ||
                            this->model_struct == "graph" ||
                            this->model_struct == "cogvlm" ||
                            this->model_struct == "deepseek_v2" ||
                            this->model_struct == "deepseek_v4" ||
                            this->model_struct == "qwen3_moe" ||
                            this->model_struct == "minimax_m2" ||
                            this->model_struct == "hunyuan" ||
                            this->model_struct == "ernie4_5" ||
                            this->model_struct == "pangu_moe" ||
                            this->model_struct == "glm4_moe" ||
                            this->model_struct == "qwen3_next" ||
                            this->model_struct == "qwen4_exp" ||
                            this->model_struct == "gemma4",
                            this->model_struct + " doesn't support float16");
        } else if (dataType == DataType::BFLOAT16) {
            AssertInFastLLM(this->use_new_engine ||
                            this->model_struct == "chatglm" ||
                            this->model_struct == "llama" ||
                            this->model_struct == "graph" ||
                            this->model_struct == "cogvlm" ||
                            this->model_struct == "deepseek_v2" ||
                            this->model_struct == "deepseek_v4" ||
                            this->model_struct == "dots3_note" ||
                            this->model_struct == "naive_n05_flash" ||
                            this->model_struct == "qwen3_moe" ||
                            this->model_struct == "minimax_m2" ||
                            this->model_struct == "hunyuan" ||
                            this->model_struct == "ernie4_5" ||
                            this->model_struct == "pangu_moe" ||
                            this->model_struct == "glm4_moe" ||
                            this->model_struct == "qwen3_next" ||
                            this->model_struct == "qwen4_exp" ||
                            this->model_struct == "ernie5_5_moe" ||
                            this->model_struct == "kimi_k3" ||
                            this->model_struct == "gemma4",
                            this->model_struct + " doesn't support bfloat16");
        } else {
            ErrorInFastLLM("SetDataType Error: datatype should be float32, float16 or bfloat16");
        }
        this->dataType = dataType;
        if (!this->useCustomKVCacheDataType) {
            this->kvCacheDataType = dataType;
        }
    }

    void basellm::SetIndexerDataType(DataType dataType) {
        AssertInFastLLM(dataType == DATA_AUTO_NONE, "--indexer_dtype is not supported by this model.");
    }

    void basellm::SetKVCacheDataType(DataType dataType) {
        if (dataType == DataType::FP4_E2M1 && this->model_type != "qwen3_5" &&
            this->model_type != "deepseek_v41" && this->model_type != "qwen4_exp") {
            ErrorInFastLLM("FP4 KV cache requires Qwen3.5, Qwen4-Exp or DeepSeek-V4.1 CUDA attention.");
        }
#ifndef USE_CUDA
        if (dataType == DataType::FP8_E4M3 || dataType == DataType::FP4_E2M1) {
            ErrorInFastLLM("SetKVCacheDataType Error: FP8/FP4 kv cache requires CUDA support.");
        }
#endif
        if (dataType == DataType::FLOAT32 ||
            dataType == DataType::FLOAT16 ||
            dataType == DataType::BFLOAT16 ||
            dataType == DataType::FP8_E4M3 || dataType == DataType::FP4_E2M1) {
            this->kvCacheDataType = dataType;
            this->useCustomKVCacheDataType = true;
        } else {
            ErrorInFastLLM("SetKVCacheDataType Error: datatype should be float32, float16, bfloat16, fp8_e4m3 or fp4_e2m1");
        }
    }

    void basellm::SetMoeAtype(DataType type) {
        if (type == DataType::DATA_AUTO_NONE) {
            this->moeAtype = DataType::FLOAT32;
            this->useCustomMoeAtype = false;
        } else if (type == DataType::FLOAT32 || type == DataType::FLOAT16 || type == DataType::BFLOAT16) {
            this->moeAtype = type;
            this->useCustomMoeAtype = true;
        } else {
            ErrorInFastLLM("SetMoeAtype Error: moe_atype should be auto, float32, float16 or bfloat16");
        }
    }

    void basellm::UpdateRotaryPtr(Data **sinDataPtr, Data **cosDataPtr, const std::string &device) {
        if (this->deviceSinDatas.find(device) == this->deviceSinDatas.end()) {
            this->deviceSinDatas[device] = new Data();
            this->deviceCosDatas[device] = new Data();
            Mul(sinData, 1.0f, *this->deviceSinDatas[device]);
            Mul(cosData, 1.0f, *this->deviceCosDatas[device]);
        }

        *sinDataPtr = this->deviceSinDatas[device];
        *cosDataPtr = this->deviceCosDatas[device];
    }

    JinjaVar ChatMessagesToJinjaVar(const ChatMessages &messages) {
        JinjaVar ret = {{"messages", fastllm::JinjaArray {}}};
        for (auto &message : messages) {
            auto msg = JinjaVar({
                {"role", message.first},
                {"content", message.second}
            });
            std::string content = message.second;
            size_t thinkEnd = content.find("</think>");
            if (thinkEnd != std::string::npos) {
                size_t thinkStart = content.find("<think>");
                if (thinkStart != std::string::npos && thinkStart < thinkEnd) {
                    msg["reasoning_content"] = content.substr(thinkStart + 7, thinkEnd - thinkStart - 7);
                }
            }
            ret["messages"].arrayValue.push_back(msg);
        }
        ret["add_generation_prompt"] = fastllm::JinjaVar{1};
        ret["tools"] = fastllm::JinjaVar{std::vector <JinjaVar>()};
        return ret;
    }

    std::string basellm::ApplyChatTemplate(const ChatMessages &messages) {
        if (this->weight.tokenizer.chatTemplate == "") {
            std::string ret = "";
            std::string user = "";
            int round = 0;
            for (auto &message : messages) {
                if (message.first == "user") {
                    user = message.second;
                } else if (message.first == "assistant") {
                    ret = MakeHistory(ret, round++, user, message.second);
                }
            }
            ret = MakeInput(ret, round, user);
            return ret;
        }
        return ApplyChatTemplate(ChatMessagesToJinjaVar(messages));
    }

    std::vector <int> basellm::ApplyChatTemplateToTokens(const ChatMessages &messages) {
        auto prompt = this->ApplyChatTemplate(messages);
        auto input = this->weight.tokenizer.Encode(prompt);
        std::vector<int> tokens;
        for (int i = 0; i < input.Count(0); i++) {
            tokens.push_back(((float *) input.cpuData)[i]);
        }
        return tokens;
    }

    std::string basellm::ApplyChatTemplate(const JinjaVar &var) {
        AssertInFastLLM(this->weight.tokenizer.chatTemplate != "",
                        "ApplyChatTemplate error: model doesn't has chat_template.");
        JinjaVar local = var;
        for (auto &it : this->weight.tokenizer.tokenizerConfig.object_items()) {
            if (it.first != "messages" && it.second.is_string()) {
                local[it.first] = it.second.string_value();
            } else if (it.first.find_last_of("_token") != std::string::npos && it.second.is_object()) {
                local[it.first] = it.second["content"].string_value();
            }
        }
        JinjaTemplate temp = JinjaTemplate(this->weight.tokenizer.chatTemplate);
        return temp.Apply(local);
    }

    std::vector <int> basellm::ApplyChatTemplateToTokens(const JinjaVar &var) {
        auto prompt = this->ApplyChatTemplate(var);
        auto input = this->weight.tokenizer.Encode(prompt);
        std::vector<int> tokens;
        for (int i = 0; i < input.Count(0); i++) {
            tokens.push_back(((float *) input.cpuData)[i]);
        }
        return tokens;
    }

    static int GetCacheLen(const Data &cache) {
        if (cache.kvMemConfig) return cache.dims.size() > 1 ? cache.dims[1] : 0;
        if (cache.isPagedKVCache) {
            if (cache.pageIndex.empty()) {
                return 0;
            }
            return (cache.pageIndex.size() - 1) * cache.pageLen + cache.lastPageLen;
        }
        if (cache.dims.size() > 1) {
            return cache.dims[1];
        }
        if (cache.expansionDims.size() > 1) {
            return cache.expansionDims[1];
        }
        return 0;
    }

    static int GetTokenGrowingCacheLen(const basellm *model, std::vector <std::pair <Data, Data> > &pastKeyValues) {
        auto tryGetLen = [&](int idx) {
            if (idx < 0 || idx >= (int)pastKeyValues.size()) {
                return 0;
            }
            auto &pastKey = pastKeyValues[idx].first;
            auto &pastValue = pastKeyValues[idx].second;
            if (pastKey.isLinearAttention || pastValue.isLinearAttention) {
                return 0;
            }
            int len = GetCacheLen(pastKey);
            if (len > 0) {
                return len;
            }
            return GetCacheLen(pastValue);
        };

        int len = tryGetLen(model->kvCacheId);
        if (len > 0) {
            return len;
        }
        for (int i = 0; i < (int)pastKeyValues.size(); i++) {
            len = tryGetLen(i);
            if (len > 0) {
                return len;
            }
        }
        return 0;
    }

    static int GetTokenGrowingCacheLen(
            const basellm *model,
            const std::vector <std::pair <Data*, Data*> > &pastKeyValues,
            int requestIndex,
            int batch) {
        int cacheBegin = 0;
        int cacheEnd = (int)pastKeyValues.size();
        bool flattenedByRequest = batch > 0 && model->block_cnt > 0 &&
            (int)pastKeyValues.size() == batch * model->block_cnt;
        if (flattenedByRequest) {
            cacheBegin = requestIndex * model->block_cnt;
            cacheEnd = cacheBegin + model->block_cnt;
        }

        auto tryGetLen = [&](int layerIndex) {
            int idx = flattenedByRequest ? cacheBegin + layerIndex : layerIndex;
            if (idx < 0 || idx >= (int)pastKeyValues.size()) {
                return 0;
            }
            auto *pastKey = pastKeyValues[idx].first;
            auto *pastValue = pastKeyValues[idx].second;
            if (pastKey == nullptr || pastValue == nullptr) {
                return 0;
            }
            if (pastKey->isLinearAttention || pastValue->isLinearAttention) {
                return 0;
            }
            int len = GetCacheLen(*pastKey);
            if (len > 0) {
                return len;
            }
            return GetCacheLen(*pastValue);
        };

        int len = tryGetLen(model->kvCacheId);
        if (len > 0) {
            return len;
        }
        int layerCount = flattenedByRequest ? model->block_cnt : cacheEnd - cacheBegin;
        for (int i = 0; i < layerCount; i++) {
            len = tryGetLen(i);
            if (len > 0) {
                return len;
            }
        }
        return 0;
    }

    std::vector<int> basellm::GetMinOutputResetLengths(
            int batch,
            const std::vector<std::pair<Data*, Data*> > &pastKeyValues,
            const std::vector<GenerationConfig> &generationConfigs) const {
        std::vector<int> resetLengths(batch, 0);
        for (int b = 0; b < batch; b++) {
            const GenerationConfig &config = generationConfigs[b];
            if (config.output_token_least <= 0) {
                continue;
            }
            int cacheLen = GetTokenGrowingCacheLen(
                this, pastKeyValues, b, batch);
            resetLengths[b] = config.output_token_least - cacheLen +
                config.input_token_length;
        }
        return resetLengths;
    }

    void basellm::ResetLogitsOfEOS(int batch, Data *logits, std::vector <std::pair <Data, Data> > &pastKeyValues,
            const GenerationConfig &generationConfig) {
        auto &config = generationConfig;
        if (config.output_token_least <= 0) {
            return;
        }
        int cacheLen = GetTokenGrowingCacheLen(this, pastKeyValues);
        if (logits->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
            bool need_reset = false;
            std::vector<int> common_eos_ids;
            common_eos_ids.push_back(this->eos_token_id);
            for (auto id: this->eos_token_ids) {
                common_eos_ids.push_back(id);
            }
            for (auto id: config.stop_token_ids) {
                common_eos_ids.push_back(id);
            }
            for (int b = 0; b < batch; b++) {
                need_reset |= config.output_token_least - cacheLen + config.input_token_length > 0;
            }
            if (need_reset) {
                ToDataType(*logits, DataType::FLOAT32);
                FastllmResetLogitsOfEOSAll(batch, logits, common_eos_ids);
            }
#endif
        } else {
            for (int b = 0; b < batch; b++) {
                if (config.output_token_least > cacheLen - config.input_token_length) {
                    ToDataType(*logits, DataType::FLOAT32);
                    float *logit = ((float*)logits->cpuData) + logits->Count(0) / batch * b;
                    logit[this->eos_token_id] = -1.0e30f;
                    for (auto id: this->eos_token_ids)
                        logit[id] = -1.0e30f;
                    for (auto id: config.stop_token_ids)
                        logit[id] = -1.0e30f;
                }
            }
        }
        return;
    }

    void basellm::ResetLogitsOfEOS(int batch, Data *logits, std::vector <std::pair <Data*, Data*> > &pastKeyValues,
            const std::vector <GenerationConfig> &generationConfigs) {
        std::vector<int> resetLengths = GetMinOutputResetLengths(
            batch, pastKeyValues, generationConfigs);
        bool needReset = false;
        for (int remaining : resetLengths) {
            needReset |= remaining > 0;
        }
        if (!needReset) {
            return;
        }
        if (logits->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
            auto buildEosIds = [&](const GenerationConfig &config) {
                std::vector<int> ids;
                ids.push_back(this->eos_token_id);
                for (auto id: this->eos_token_ids) {
                    ids.push_back(id);
                }
                for (auto id: config.stop_token_ids) {
                    ids.push_back(id);
                }
                return ids;
            };
            bool all_need_reset = true, same_eos_ids = true;
            std::vector<int> common_eos_ids;
            for (int b = 0; b < batch; b++) {
                auto &config = generationConfigs[b];
                bool curNeedReset = resetLengths[b] > 0;
                all_need_reset &= curNeedReset;
                std::vector<int> cur_eos_ids = buildEosIds(config);
                if (b == 0) {
                    common_eos_ids = std::move(cur_eos_ids);
                } else if (cur_eos_ids != common_eos_ids) {
                    same_eos_ids = false;
                }
            }
            ToDataType(*logits, DataType::FLOAT32);
            if (all_need_reset && same_eos_ids) {
                FastllmResetLogitsOfEOSAll(batch, logits, common_eos_ids);
            } else {
                std::vector<int> eos_nums, eos_ids;
                for (int b = 0; b < batch; b++) {
                    auto &config = generationConfigs[b];
                    std::vector<int> cur_eos_ids = buildEosIds(config);
                    eos_nums.push_back((int)cur_eos_ids.size());
                    eos_ids.insert(eos_ids.end(), cur_eos_ids.begin(), cur_eos_ids.end());
                }
                FastllmResetLogitsOfEOS(batch, logits, resetLengths, eos_nums, eos_ids);
            }
#endif
        } else {
            ToDataType(*logits, DataType::FLOAT32);
            for (int b = 0; b < batch; b++) {
                auto &config = generationConfigs[b];
                if (resetLengths[b] > 0) {
                    float *logit = ((float*)logits->cpuData) + logits->Count(0) / batch * b;
                    logit[this->eos_token_id] = -1.0e30f;
                    for (auto id: this->eos_token_ids)
                        logit[id] = -1.0e30f;
                    for (auto id: config.stop_token_ids)
                        logit[id] = -1.0e30f;
                }
            }
        }
        return;
    }

    void basellm::AutoWarmup() {
        ReportModelLoadProgress("warmup", 0, 1);
        if (GetFastllmEnv().skipWarmup) {
            if (contextPlan.requestedLength > 0) {
                throw std::runtime_error("Explicit context length requires warmup to validate KV capacity.");
            }
#if defined(FASTLLM_DISK_PREFIX_CACHE)
            InitializePersistentPrefixCache();
#endif
            ReportModelLoadProgress("warmup", 1, 1);
            return;
        }
        struct AutoWarmupFinishGuard {
            basellm *model;
            int uncaughtExceptions;
            AutoWarmupFinishGuard(basellm *model)
                : model(model), uncaughtExceptions(std::uncaught_exceptions()) {}
            ~AutoWarmupFinishGuard() noexcept(false) {
                const bool unwinding =
                    std::uncaught_exceptions() != uncaughtExceptions;
#ifdef USE_CUDA
                auto finishCudaWarmup = []() {
                    // warmup 结束后切回异步集合通信：此时内存池已热，稳态前向基本不再触发真实 cudaMalloc，
                    // 异步发射安全且能恢复通信/计算重叠的吞吐。warmup 及之前(权重加载)保持同步以防死锁。
                    FastllmCudaSetNcclForceSync(false);
                };
#else
                auto finishCudaWarmup = []() {};
#endif
                try {
                    model->OnAutoWarmupFinished();
                } catch (const std::exception &error) {
                    finishCudaWarmup();
                    if (!unwinding) {
                        throw;
                    }
                    fprintf(stderr,
                            "[Fastllm] AutoWarmup cleanup failed while handling another exception: %s\n",
                            error.what());
                    fflush(stderr);
                    return;
                } catch (...) {
                    finishCudaWarmup();
                    if (!unwinding) {
                        throw;
                    }
                    fprintf(stderr,
                            "[Fastllm] AutoWarmup cleanup failed with an unknown error while handling another exception.\n");
                    fflush(stderr);
                    return;
                }
                finishCudaWarmup();
                if (!unwinding) {
                    model->ValidateContextCapacity();
                    ReportModelLoadProgress("warmup", 1, 1);
                }
            }
        } autoWarmupFinishGuard(this);
        struct AutoWarmupRunningGuard {
            basellm *model;
            AutoWarmupRunningGuard(basellm *model) : model(model) {
                model->autoWarmupRunning.store(true);
            }
            ~AutoWarmupRunningGuard() {
                model->autoWarmupRunning.store(false);
            }
        } autoWarmupRunningGuard(this);
        if (!this->use_new_engine) {
            WarmupNumaMoeWeights();
            WarmUp();
            WarmupNumaMoeWeights();
            return;
        }

        printf("Warmup...\n");
        fflush(stdout);
        Prepare();
        WarmupNumaMoeWeights();
        if (kvMemConfig.enabled) {
            WarmupKvMem();
            return;
        }

        int pageLen = fastllm::GetPageLen();
        int len = this->GetChunkedPrefillSize();
        int cacheSizingLen = len;
        auto usesDiskDevice = [](const std::map<std::string, int> &deviceMap) {
            for (const auto &it : deviceMap) {
                if (it.second > 0 &&
                    (it.first == "disk" ||
                     (it.first.size() > 5 && it.first.compare(0, 5, "disk:") == 0))) {
                    return true;
                }
            }
            return false;
        };
        if (usesDiskDevice(this->deviceMap) ||
            usesDiskDevice(this->moeDeviceMap) ||
            usesDiskDevice(this->layeredMoeDeviceMap)) {
            // A long synthetic prefill touches nearly every MoE expert and
            // defeats transient disk loading. One token is enough to establish
            // cache shapes; real prefills still use their full request length.
            if (len > 1 && this->verbose) {
                printf("[Fastllm] AutoWarmup disk prefill length clamped from %d to 1.\n", len);
            }
            len = 1;
        }
        bool autoCalcPages = (fastllm::GetMaxTokens() <= 0);
        if (!autoCalcPages && fastllm::GetMaxTokens() > 0 && pageLen > 0) {
            int maxWarmupLen = std::max(1, fastllm::GetMaxTokens() - pageLen);
            if (len > maxWarmupLen) {
                if (this->verbose) {
                    printf("[Fastllm] AutoWarmup prefill length clamped from %d to %d by explicit KV cache token limit %d.\n",
                           len, maxWarmupLen, fastllm::GetMaxTokens());
                }
                len = maxWarmupLen;
            }
        }
#ifdef USE_CUDA
        const bool userSetMaxBatch = this->maxBatch > 0;
        const int userMaxBatch = this->maxBatch;
#endif
        int minPages = -1;
        PagedCacheManager *autoWarmupPagedCacheManager = nullptr;
        bool useGPUForwardForWarmup = this->CanUseGPUForward();

#ifdef USE_CUDA
        auto printCudaWarmupPoolStats = [&](const char *stage) {
            if (!this->verbose) {
                return;
            }
            printf("[Fastllm] AutoWarmup CUDA pool after %s:\n", stage);
            FastllmCudaMemPoolStats();
        };
#endif

        auto runWarmupForward = [&](int batch,
                                    const Data &warmupInputIds,
                                    const std::vector <Data*> &warmupAttentionMasks,
                                    const std::vector <Data*> &warmupPositionIds,
                                    const std::vector <int> &warmupSeqLens,
                                    std::vector <std::pair <Data*, Data*> > &warmupPastKeyValues,
                                    const std::vector <GenerationConfig> &warmupGenerationConfigs,
                                    const LastTokensManager &warmupLastTokens) -> std::vector<int> {
            const bool timed = LoadStageTimingEnabled();
            const auto start = timed ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
            auto finish = [&]() {
                if (timed) {
                    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - start).count();
                    printf("[Fastllm] AutoWarmup forward timing: batch=%d tokens=%llu time=%lld us.\n",
                           batch, (unsigned long long)warmupInputIds.Count(0), (long long)us);
                    fflush(stdout);
                }
            };
            if (useGPUForwardForWarmup) {
                auto result = ForwardGPU(batch, warmupInputIds, warmupAttentionMasks, warmupPositionIds,
                                         warmupSeqLens, warmupPastKeyValues, warmupGenerationConfigs,
                                         warmupLastTokens, nullptr);
                finish();
                return result;
            }
            auto result = ForwardV2(batch, warmupInputIds, warmupAttentionMasks, warmupPositionIds,
                                    warmupSeqLens, warmupPastKeyValues, warmupGenerationConfigs,
                                    warmupLastTokens, nullptr);
            finish();
            return result;
        };

        auto captureWarmupPagedCacheManager = [&](std::vector <std::pair <Data, Data> > &storage) {
            if (this->kvCacheId >= 0 && this->kvCacheId < (int)storage.size()) {
                autoWarmupPagedCacheManager = storage[this->kvCacheId].first.pagedKVCacheData;
            }
        };

        if (autoCalcPages) {
            // Disk mode may shorten only the synthetic forward. Preserve the
            // normal KV-cache capacity derived from the configured chunk size.
            minPages = cacheSizingLen / pageLen + 2;
            fastllm::SetMaxTokens(minPages * pageLen);
        }

#ifdef USE_CUDA
        if (len > 1) {
            // Load long-lived weights before the large prefill warmup creates
            // sequence-length-sized activation blocks in the CUDA pool.
            // Step3.5 CUDA graph must avoid a len=1 warmup here: that enters the
            // decode path and leaves decode-side CUDA state incompatible with the
            // later batch graph capture.
            const int weightWarmupLen =
                (GetFastllmEnv().cudaGraph && this->model_type == "step3p5") ? 2 : 1;
            if (weightWarmupLen > 1) {
                printf("[Fastllm] Step3.5 CUDA graph: use AutoWarmup weight prefill forward.\n");
            }
            std::vector <float> weightWarmupIds(weightWarmupLen, 1.0f);
            Data weightWarmupInputIds = Data(DataType::FLOAT32, {1, weightWarmupLen}, weightWarmupIds);
            std::vector <float> weightWarmupPosData(weightWarmupLen);
            for (int i = 0; i < weightWarmupLen; i++) weightWarmupPosData[i] = i;
            Data weightWarmupPositionIds = Data(this->dataType, {1, weightWarmupLen}, weightWarmupPosData);
            std::vector <Data*> weightWarmupAttentionMasks = {nullptr};
            std::vector <Data*> weightWarmupPositionIdsVec = {&weightWarmupPositionIds};
            std::vector <int> weightWarmupSeqLens = {weightWarmupLen};
            std::vector <std::pair <Data, Data> > weightWarmupPastKeyValuesStorage;
            std::vector <std::pair <Data*, Data*> > weightWarmupPastKeyValues;
            for (int i = 0; i < block_cnt; i++) {
                weightWarmupPastKeyValuesStorage.push_back(std::make_pair(Data(this->kvCacheDataType), Data(this->kvCacheDataType)));
                weightWarmupPastKeyValuesStorage.back().first.SetKVCache();
                weightWarmupPastKeyValuesStorage.back().second.SetKVCache();
            }
            for (int i = 0; i < block_cnt; i++) {
                weightWarmupPastKeyValues.push_back(std::make_pair(&weightWarmupPastKeyValuesStorage[i].first, &weightWarmupPastKeyValuesStorage[i].second));
            }
            GenerationConfig weightWarmupGenerationConfig;
            std::vector <GenerationConfig> weightWarmupGenerationConfigs = {weightWarmupGenerationConfig};
            LastTokensManager weightWarmupLastTokens;
            runWarmupForward(1, weightWarmupInputIds, weightWarmupAttentionMasks, weightWarmupPositionIdsVec,
                             weightWarmupSeqLens, weightWarmupPastKeyValues, weightWarmupGenerationConfigs,
                             weightWarmupLastTokens);

            for (auto &kv : weightWarmupPastKeyValuesStorage) {
                kv.first.pageIndex.clear();
                kv.first.pagedKVCacheData = nullptr;
                kv.first.isPagedKVCache = false;
                kv.second.pageIndex.clear();
                kv.second.pagedKVCacheData = nullptr;
                kv.second.isPagedKVCache = false;
            }
            weightWarmupPastKeyValuesStorage.clear();
            weightWarmupPastKeyValues.clear();
            ClearAllPagedCacheManagers();
            FastllmCudaClearBigBuffer();
            printCudaWarmupPoolStats("weight warmup cleanup");
            // 一次前向会补全模型在 PrepareMoeWeights 中延迟生成的
            // gateup 等派生权重；此后即可把剩余 NUMA 专家全部注册。
            WarmupNumaMoeWeights();
        }
#endif

        std::vector <float> ids(len, 1.0f);
        Data inputIds = Data(DataType::FLOAT32, {1, len}, ids);
        std::vector <float> posData(len);
        for (int i = 0; i < len; i++) posData[i] = i;
        Data positionIds = Data(this->dataType, {1, len}, posData);
        std::vector <Data*> attentionMasks = {nullptr};
        std::vector <Data*> positionIdsVec = {&positionIds};
        std::vector <int> seqLens = {len};
        std::vector <std::pair <Data, Data> > pastKeyValuesStorage;
        std::vector <std::pair <Data*, Data*> > pastKeyValues;
        for (int i = 0; i < block_cnt; i++) {
            pastKeyValuesStorage.push_back(std::make_pair(Data(this->kvCacheDataType), Data(this->kvCacheDataType)));
            pastKeyValuesStorage.back().first.SetKVCache();
            pastKeyValuesStorage.back().second.SetKVCache();
        }
        for (int i = 0; i < block_cnt; i++) {
            pastKeyValues.push_back(std::make_pair(&pastKeyValuesStorage[i].first, &pastKeyValuesStorage[i].second));
        }
        GenerationConfig generationConfig;
        std::vector <GenerationConfig> generationConfigs = {generationConfig};
        LastTokensManager lastTokens;
        runWarmupForward(1, inputIds, attentionMasks, positionIdsVec, seqLens, pastKeyValues, generationConfigs, lastTokens);
        // 无 CUDA weight warmup（或模型仍有延迟权重）时在这里兜底，
        // 确保后续 batch/decode warmup 不再触发专家首次注册。
        WarmupNumaMoeWeights();
#ifdef USE_CUDA
        printCudaWarmupPoolStats("initial prefill");
#endif

        this->kvCacheId = 0;
        elementsInKVCachePerToken = 0;
        bool foundTokenGrowingCache = false;
        bool hasCudaTokenGrowingCache = false;
        std::vector <long long> layerElementsPerToken(block_cnt, 0);
        int tokenGrowingLayerCount = 0, linearLayerCount = 0;
        int boundedLayerCount = 0;
        long long linearFixedBytes = 0;
        const bool boundedCacheUsesTokenGrowingStorage =
            useGPUForwardForWarmup &&
            this->BoundedKVCacheUsesTokenGrowingStorage();
#ifdef USE_CUDA
        std::map<int, long long> deviceLinearFixedBytes;
        auto accountCudaLinearFixedBytes = [&](const Data &cache) {
            bool accountedLocalShard = false;
            if (cache.multiDeviceData && !cache.multiDeviceDatas.empty()) {
                for (auto &it : cache.multiDeviceDatas) {
                    Data *local = it.second;
                    if (local == nullptr || local->dataDevice != DataDevice::CUDA ||
                        local->dims.empty()) {
                        continue;
                    }
                    deviceLinearFixedBytes[it.first] += local->GetBytes();
                    accountedLocalShard = true;
                }
            }
            if (!accountedLocalShard && cache.dataDevice == DataDevice::CUDA &&
                !cache.dims.empty()) {
                int id = cache.dataDeviceIds.empty() ? 0 : cache.dataDeviceIds[0];
                deviceLinearFixedBytes[id] += cache.GetBytes();
            }
        };
#endif
        for (int i = 0; i < block_cnt; i++) {
            auto &pastKey = pastKeyValuesStorage[i].first;
            auto &pastValue = pastKeyValuesStorage[i].second;
            if (pastKey.isLinearAttention || pastValue.isLinearAttention) {
                linearLayerCount++;
                // Some hybrid linear-attention implementations only use one
                // member of the key/value pair for their recurrent state.  The
                // unused member is deliberately left with an empty shape, for
                // which Data::GetBytes() is undefined.
                if (!pastKey.dims.empty()) {
                    linearFixedBytes += pastKey.GetBytes();
                }
                if (!pastValue.dims.empty()) {
                    linearFixedBytes += pastValue.GetBytes();
                }
#ifdef USE_CUDA
                accountCudaLinearFixedBytes(pastKey);
                accountCudaLinearFixedBytes(pastValue);
#endif
                continue;
            }
            if (pastKey.dims.size() < 3 || pastValue.dims.size() < 3) {
                continue;
            }
            int retainedTokens = this->GetKVCacheRetainedTokens(i);
            if (retainedTokens >= 0 && boundedCacheUsesTokenGrowingStorage) {
                retainedTokens = -1;
            }
            if (retainedTokens >= 0) {
                boundedLayerCount++;
                // The generic non-paged path compacts in blocks to avoid a
                // memmove on every decode token. A paged GPU path can also
                // hold one complete prefill chunk before reclaiming old pages,
                // so reserve the larger of those two transient tails.
                int compactBlock = 64;
#ifdef USE_CUDA
                compactBlock = 128;
#endif
                int prefillChunk = this->GetChunkedPrefillSize();
                if (prefillChunk > 0) {
                    compactBlock = std::max(compactBlock, prefillChunk);
                }
                int capacityTokens = retainedTokens + compactBlock;
                long long keyElements =
                    (long long)pastKey.dims[0] * pastKey.dims[2];
                long long valueElements =
                    (long long)pastValue.dims[0] * pastValue.dims[2];
                linearFixedBytes +=
                    GetDataBytes(pastKey.dataType, capacityTokens, keyElements) +
                    GetDataBytes(pastValue.dataType, capacityTokens, valueElements);
#ifdef USE_CUDA
                auto accountBoundedCudaCache = [&](const Data &cache) {
                    bool accountedLocal = false;
                    if (cache.multiDeviceData && !cache.multiDeviceDatas.empty()) {
                        for (auto &it : cache.multiDeviceDatas) {
                            Data *local = it.second;
                            if (local == nullptr ||
                                local->dataDevice != DataDevice::CUDA ||
                                local->dims.size() < 3) {
                                continue;
                            }
                            long long elements =
                                (long long)local->dims[0] * local->dims[2];
                            deviceLinearFixedBytes[it.first] += GetDataBytes(
                                local->dataType, capacityTokens, elements);
                            accountedLocal = true;
                        }
                    }
                    if (!accountedLocal &&
                        cache.dataDevice == DataDevice::CUDA &&
                        cache.dims.size() >= 3) {
                        int id = cache.dataDeviceIds.empty() ? 0 :
                                 cache.dataDeviceIds[0];
                        long long elements =
                            (long long)cache.dims[0] * cache.dims[2];
                        deviceLinearFixedBytes[id] += GetDataBytes(
                            cache.dataType, capacityTokens, elements);
                    }
                };
                accountBoundedCudaCache(pastKey);
                accountBoundedCudaCache(pastValue);
#endif
                continue;
            }
#ifdef USE_CUDA
            auto cacheUsesCuda = [](const Data &cache) {
                if (cache.dataDevice == DataDevice::CUDA) {
                    return true;
                }
                for (auto &it : cache.multiDeviceDatas) {
                    if (it.second != nullptr && it.second->dataDevice == DataDevice::CUDA) {
                        return true;
                    }
                }
                return false;
            };
            hasCudaTokenGrowingCache = hasCudaTokenGrowingCache ||
                                       cacheUsesCuda(pastKey) || cacheUsesCuda(pastValue);
#endif
            tokenGrowingLayerCount++;
            if (!foundTokenGrowingCache) {
                this->kvCacheId = i;
                foundTokenGrowingCache = true;
            }

            layerElementsPerToken[i] =
                (long long)pastKey.dims[0] * pastKey.dims[2] +
                (long long)pastValue.dims[0] * pastValue.dims[2];
            elementsInKVCachePerToken += layerElementsPerToken[i];
        }

        long long bytesPerToken = 0;
        if (elementsInKVCachePerToken > 0) {
            bytesPerToken = GetDataBytes(this->kvCacheDataType, 1, elementsInKVCachePerToken);
        }
        if (autoCalcPages) {
            printf("[Fastllm] AutoWarmup stats: tokenGrowingLayers=%d, boundedLayers=%d, linearLayers=%d, fixedCachePerRequest=%.2f MB, kvBytesPerToken=%.2f KB, firstKVLayer=%d.\n",
                   tokenGrowingLayerCount, boundedLayerCount, linearLayerCount,
                   linearFixedBytes / 1e6,
                   bytesPerToken / 1024.0, this->kvCacheId);
#ifdef USE_CUDA
            for (auto &it : deviceLinearFixedBytes) {
                printf("[Fastllm] AutoWarmup GPU %d: fixedCache=%.2f MB/request.\n",
                       it.first, it.second / 1e6);
            }
#endif
        }
        captureWarmupPagedCacheManager(pastKeyValuesStorage);

        auto releaseWarmupPagedCachePages = [&](std::vector <std::pair <Data, Data> > &storage) {
            for (auto &kv : storage) {
                ReleasePagedCachePages(kv.first);
                kv.first.pagedKVCacheData = nullptr;
                kv.first.isPagedKVCache = false;
                ReleasePagedCachePages(kv.second);
                kv.second.pagedKVCacheData = nullptr;
                kv.second.isPagedKVCache = false;
            }
        };

        auto runBatchSeqWarmup = [&](const std::vector<int> &warmSeqLens, bool samplingWarmup) {
            int batch = (int)warmSeqLens.size();
            if (batch <= 0) {
                return;
            }
            int totalTokens = 0;
            for (int seqLen : warmSeqLens) {
                if (seqLen <= 0) {
                    return;
                }
                totalTokens += seqLen;
            }

            pastKeyValuesStorage.clear();
            pastKeyValues.clear();
            pastKeyValuesStorage.reserve((size_t)batch * block_cnt);
            pastKeyValues.reserve((size_t)batch * block_cnt);
            for (int b = 0; b < batch; b++) {
                for (int i = 0; i < block_cnt; i++) {
                    pastKeyValuesStorage.push_back(std::make_pair(Data(this->kvCacheDataType), Data(this->kvCacheDataType)));
                    pastKeyValuesStorage.back().first.SetKVCache();
                    pastKeyValuesStorage.back().second.SetKVCache();
                    pastKeyValues.push_back(std::make_pair(&pastKeyValuesStorage.back().first,
                                                           &pastKeyValuesStorage.back().second));
                }
            }

            std::vector<float> shortInputIdsHost(totalTokens, 1.0f);
            Data shortInputIds = Data(DataType::FLOAT32, {1, totalTokens}, shortInputIdsHost);
            std::vector<Data> shortPositionIdsStorage;
            std::vector<Data*> shortPositionIdsVec;
            shortPositionIdsStorage.reserve(batch);
            shortPositionIdsVec.reserve(batch);
            for (int b = 0; b < batch; b++) {
                int seqLen = warmSeqLens[b];
                std::vector<float> shortPos(seqLen);
                for (int i = 0; i < seqLen; i++) {
                    shortPos[i] = (float)i;
                }
                // Position ids are scalar indices, independent of the model's
                // activation/weight dtype.  Keeping them in FP32 also avoids
                // callers accidentally interpreting a packed FP16 buffer as
                // float values.
                shortPositionIdsStorage.push_back(Data(DataType::FLOAT32, {1, seqLen}, shortPos));
                shortPositionIdsVec.push_back(&shortPositionIdsStorage.back());
            }
            std::vector <Data*> shortAttentionMasks(batch, nullptr);
            std::vector <GenerationConfig> shortGenerationConfigs(batch);
            if (samplingWarmup) {
                for (auto &config : shortGenerationConfigs) {
                    config.top_k = 5;
                    config.top_p = 0.95f;
                    config.temperature = 0.6f;
                }
            }
            LastTokensManager shortLastTokens(batch, shortGenerationConfigs[0].last_n);

            runWarmupForward(batch, shortInputIds, shortAttentionMasks, shortPositionIdsVec,
                             warmSeqLens, pastKeyValues, shortGenerationConfigs, shortLastTokens);
            captureWarmupPagedCacheManager(pastKeyValuesStorage);
            releaseWarmupPagedCachePages(pastKeyValuesStorage);
        };

        auto runUniformBatchWarmup = [&](int batch, int tokensPerRequest, bool samplingWarmup) {
            runBatchSeqWarmup(std::vector<int>(batch, tokensPerRequest), samplingWarmup);
        };

        auto runSamplingPrefillWarmup = [&](int targetBatch, const char *label) {
            int warmLen = len;
            int budgetPages = 0;
            if (pageLen > 0 && fastllm::GetMaxTokens() > 0) {
                budgetPages = (fastllm::GetMaxTokens() + pageLen - 1) / pageLen;
                warmLen = std::min(warmLen, budgetPages * pageLen);
            }
            if (warmLen <= 2 || targetBatch <= 1) {
                return;
            }
            int samplingPrefillBatch = std::max(1, std::min(targetBatch, warmLen));
            if (budgetPages > 0) {
                // 按每条请求 ceil(seqLen / pageLen) 计算实际占用页数;
                // 均分后每条请求可能跨多页, 直接用 batch 数估页会低估, 导致 warmup 超出页预算
                auto splitPages = [&](int batch) {
                    int pages = 0;
                    int base = warmLen / batch;
                    int extra = warmLen % batch;
                    for (int i = 0; i < batch; i++) {
                        int seqLen = base + (i < extra ? 1 : 0);
                        pages += (seqLen + pageLen - 1) / pageLen;
                    }
                    return pages;
                };
                while (samplingPrefillBatch > 1 && splitPages(samplingPrefillBatch) > budgetPages) {
                    samplingPrefillBatch--;
                }
            }
            std::vector<int> samplingPrefillSeqLens(
                samplingPrefillBatch, warmLen / samplingPrefillBatch);
            int extraTokens = warmLen % samplingPrefillBatch;
            for (int i = 0; i < extraTokens; i++) {
                samplingPrefillSeqLens[i]++;
            }
            int maxTokensPerRequest = samplingPrefillSeqLens.empty() ? 0 : samplingPrefillSeqLens[0];
            printf("[Fastllm] AutoWarmup CUDA sampling prefill warmup (%s): batch %d, total tokens %d, max tokens/request %d.\n",
                   label, samplingPrefillBatch, warmLen, maxTokensPerRequest);
            runBatchSeqWarmup(samplingPrefillSeqLens, true);
        };

        if (hasCudaTokenGrowingCache &&
            (autoCalcPages || linearFixedBytes > 0)) {
#ifdef USE_CUDA
            std::set <int> deviceIds;

            long long bytesPerPage = 0;
            std::map <int, long long> deviceBytesPerPage;
            std::map <int, long long> deviceDelayedCacheBytesPerPage;
            std::map <int, int> deviceLayerCount;
            auto updateDelayedCacheReserve = [&](int id,
                                                 long long keyElementsPerToken,
                                                 long long valueElementsPerToken) {
                if (id < 0 || keyElementsPerToken <= 0 || valueElementsPerToken <= 0) {
                    return;
                }
                long long keyBytesPerPage = GetDataBytes(this->kvCacheDataType, pageLen, keyElementsPerToken);
                long long valueBytesPerPage = GetDataBytes(this->kvCacheDataType, pageLen, valueElementsPerToken);
                long long layerPairBytesPerPage = keyBytesPerPage + valueBytesPerPage;
                deviceDelayedCacheBytesPerPage[id] =
                    std::max(deviceDelayedCacheBytesPerPage[id], layerPairBytesPerPage);
            };
            for (int i = 0; i < block_cnt; i++) {
                if (layerElementsPerToken[i] <= 0) {
                    continue;
                }
                auto &pastKey = pastKeyValuesStorage[i].first;
                auto &pastValue = pastKeyValuesStorage[i].second;
                bool accountedByLocalShard = false;
                long long layerBytesPerPage = GetDataBytes(this->kvCacheDataType, pageLen, layerElementsPerToken[i]);

                if (pastKey.multiDeviceData && pastValue.multiDeviceData &&
                    !pastKey.multiDeviceDatas.empty() && !pastValue.multiDeviceDatas.empty()) {
                    for (auto &it : pastKey.multiDeviceDatas) {
                        int id = it.first;
                        if (pastValue.multiDeviceDatas.find(id) == pastValue.multiDeviceDatas.end()) {
                            continue;
                        }
                        Data *localKey = it.second;
                        Data *localValue = pastValue.multiDeviceDatas[id];
                        if (localKey == nullptr || localValue == nullptr ||
                            localKey->dataDevice != DataDevice::CUDA || localValue->dataDevice != DataDevice::CUDA ||
                            localKey->dims.size() < 3 || localValue->dims.size() < 3 ||
                            localKey->isLinearAttention || localValue->isLinearAttention) {
                            continue;
                        }

                        long long localKeyElementsPerToken =
                            (long long)localKey->dims[0] * localKey->dims[2];
                        long long localValueElementsPerToken =
                            (long long)localValue->dims[0] * localValue->dims[2];
                        long long localElementsPerToken =
                            localKeyElementsPerToken + localValueElementsPerToken;
                        long long localBytesPerPage = GetDataBytes(this->kvCacheDataType, pageLen, localElementsPerToken);
                        deviceIds.insert(id);
                        deviceBytesPerPage[id] += localBytesPerPage;
                        updateDelayedCacheReserve(id, localKeyElementsPerToken, localValueElementsPerToken);
                        deviceLayerCount[id]++;
                        accountedByLocalShard = true;
                    }
                }

                if (!accountedByLocalShard) {
                    int id = -1;
                    if (pastKey.dataDevice == DataDevice::CUDA) {
                        id = pastKey.dataDeviceIds.empty() ? 0 : pastKey.dataDeviceIds[0];
                    } else if (pastValue.dataDevice == DataDevice::CUDA) {
                        id = pastValue.dataDeviceIds.empty() ? 0 : pastValue.dataDeviceIds[0];
                    }
                    if (id >= 0) {
                        deviceIds.insert(id);
                        deviceBytesPerPage[id] += layerBytesPerPage;
                        long long keyElementsPerToken = (long long)pastKey.dims[0] * pastKey.dims[2];
                        long long valueElementsPerToken = (long long)pastValue.dims[0] * pastValue.dims[2];
                        updateDelayedCacheReserve(id, keyElementsPerToken, valueElementsPerToken);
                        deviceLayerCount[id]++;
                    }
                }
                bytesPerPage += layerBytesPerPage;
            }

            for (int id : deviceIds) {
                long long extra = std::max(0LL,
                    this->GetAutoWarmupCudaAdditionalCacheBytesPerToken(id));
                deviceDelayedCacheBytesPerPage[id] += extra * pageLen;
                if (extra > 0) {
                    printf("[Fastllm] AutoWarmup GPU %d: additional model KV pool %.2f KB/token, %.2f MB/page.\n",
                           id, extra / 1024.0, extra * pageLen / 1e6);
                }
            }

            bool updatedPages = false;
            int calculatedMaxPages = -1;
            std::string fallbackReason = "";
            int autoLinearAttentionBatchLimit = -1;
            int autoLinearAttentionBatchLimitDevice = -1;
            long long autoLinearAttentionBatchLimitBytes = linearFixedBytes;

            for (auto &kv : pastKeyValuesStorage) {
                kv.first.pageIndex.clear();
                kv.first.pagedKVCacheData = nullptr;
                kv.first.isPagedKVCache = false;
                kv.second.pageIndex.clear();
                kv.second.pagedKVCacheData = nullptr;
                kv.second.isPagedKVCache = false;
            }
            // Tensor-parallel KV cache shards live in multiDeviceDatas. Destroy those
            // Data objects before tearing down the global paged cache managers, or
            // their destructors will release page indices through dangling managers.
            pastKeyValuesStorage.clear();
            pastKeyValues.clear();
            autoWarmupPagedCacheManager = nullptr;
            ClearAllPagedCacheManagers();
            printCudaWarmupPoolStats("paged cache cleanup");

            auto getBaseBatchLimit = [&]() -> int {
                int batchLimit = userSetMaxBatch ? userMaxBatch : 512;
                batchLimit = NormalizeMaxBatchByModelCapability(this, batchLimit);
                return std::max(1, batchLimit);
            };
            auto getCudaWarmupBatchLimit = [&]() -> int {
                int batchLimit = getBaseBatchLimit();
                if ((!userSetMaxBatch || !autoCalcPages) &&
                    autoLinearAttentionBatchLimit > 0) {
                    batchLimit = std::min(batchLimit, autoLinearAttentionBatchLimit);
                }
                return std::max(1, batchLimit);
            };
            auto getDeviceLinearFixedBytes = [&](int id) -> long long {
                auto it = deviceLinearFixedBytes.find(id);
                if (it != deviceLinearFixedBytes.end()) {
                    return std::max(0LL, it->second);
                }
                // When warmup exposes no local CUDA metadata at all, retain the
                // old global estimate as a conservative compatibility fallback.
                return deviceLinearFixedBytes.empty() ?
                    std::max(0LL, linearFixedBytes) : 0LL;
            };
            auto updateLinearAttentionBatchLimit = [&](int id, long long avail) {
                // In auto-page mode an explicit max_batch is already included in
                // fitPagesWithLinearReserve(), which reduces the KV page count to
                // preserve the requested concurrency.  With an explicit --tokens
                // value the page count is not ours to reduce, so max_batch becomes
                // an upper bound and must still be clamped to the safe fixed-state
                // budget.  Otherwise hybrid linear-attention models can admit all
                // requests and fail only when their per-request recurrent states
                // are materialized in a later add-prefill.
                if ((autoCalcPages && userSetMaxBatch) ||
                    linearFixedBytes <= 0) {
                    return;
                }
                long long linearBytesOnDevice = getDeviceLinearFixedBytes(id);
                long long oneRequestRuntimeReserve = std::max(
                    0LL, this->GetAutoWarmupCudaRuntimeReserveBytes(id, 1));
                if (linearBytesOnDevice <= 0 && oneRequestRuntimeReserve <= 0) {
                    return;
                }
                auto recordLimit = [&](int limit) {
                    if (autoLinearAttentionBatchLimit <= 0 ||
                        limit < autoLinearAttentionBatchLimit) {
                        autoLinearAttentionBatchLimit = limit;
                        autoLinearAttentionBatchLimitDevice = id;
                        autoLinearAttentionBatchLimitBytes = linearBytesOnDevice;
                    }
                };
                // Telemetry reached this cache-bearing device, but there is no
                // usable budget after the configured reserve.  Do not leave an
                // explicit-token deployment advertising the unconstrained batch;
                // retain one request so the model can still make progress.
                if (avail <= 0) {
                    recordLimit(1);
                    return;
                }
                int budgetPercent = std::max(
                    1, std::min(100,
                                this->GetAutoWarmupLinearAttentionBatchBudgetPercent()));
                __int128 budget = (__int128)avail * budgetPercent / 100;
                int low = 0, high = getBaseBatchLimit();
                while (low < high) {
                    int mid = low + (high - low + 1) / 2;
                    long long runtimeReserve = std::max(
                        0LL, this->GetAutoWarmupCudaRuntimeReserveBytes(id, mid));
                    __int128 fixedNeed = (__int128)mid * linearBytesOnDevice +
                                         (__int128)runtimeReserve;
                    if (fixedNeed <= budget) {
                        low = mid;
                    } else {
                        high = mid - 1;
                    }
                }
                // A model must always be able to make progress with one request,
                // even when its unavoidable fixed state exceeds the target share.
                int limit = std::max(1, low);
                recordLimit(limit);
            };
            bool skipShortWarmupForward =
                GetFastllmEnv().cudaGraph && this->model_type == "step3p5";
            if (skipShortWarmupForward) {
                printf("[Fastllm] Step3.5 CUDA graph: skip AutoWarmup pre-page buffer warmup.\n");
            } else {
                int prePageWarmupBatch = getCudaWarmupBatchLimit();
                if (minPages > 0) {
                    prePageWarmupBatch = std::min(prePageWarmupBatch, minPages);
                }
                prePageWarmupBatch = std::max(1, std::min(prePageWarmupBatch, 16));
                printf("[Fastllm] AutoWarmup CUDA pre-page buffer warmup up to %d before cache sizing.\n",
                       prePageWarmupBatch);

                std::vector<int> prePageWarmupBatches;
                for (int batch = 1; batch < prePageWarmupBatch; batch *= 2) {
                    prePageWarmupBatches.push_back(batch);
                }
                if (prePageWarmupBatches.empty() || prePageWarmupBatches.back() != prePageWarmupBatch) {
                    prePageWarmupBatches.push_back(prePageWarmupBatch);
                }
                for (int batch : prePageWarmupBatches) {
                    runUniformBatchWarmup(batch, 1, false);
                }
                runUniformBatchWarmup(prePageWarmupBatch, 1, true);

                int smallPrefillLimit = std::min(len, 16);
                for (int warmLen = 2; warmLen <= smallPrefillLimit; warmLen *= 2) {
                    printf("[Fastllm] AutoWarmup CUDA sampling small prefill warmup: tokens %d.\n", warmLen);
                    runBatchSeqWarmup({warmLen}, true);
                }
                runSamplingPrefillWarmup(prePageWarmupBatch, "pre-page");

                pastKeyValuesStorage.clear();
                pastKeyValues.clear();
                autoWarmupPagedCacheManager = nullptr;
                ClearAllPagedCacheManagers();
                printCudaWarmupPoolStats("pre-page buffer warmup");
            }

            auto freeSizes = FastllmCudaGetFreeSizes();
            auto totalSizes = FastllmCudaGetTotalSizes();
            auto getCudaRuntimeHeadroom = [&](int id, long long avail) -> long long {
                return CudaCacheRuntimeHeadroom(
                    id >= 0 && id < (int)totalSizes.size() ? totalSizes[id] : 0, avail);
            };
            auto fitPagesWithLinearReserve = [&](int id, long long avail, long long kvBytesPerPage) -> int {
                if (avail <= 0 || kvBytesPerPage <= 0) {
                    return 0;
                }
                long long delayedCacheBytesPerPage =
                    deviceDelayedCacheBytesPerPage.count(id) ? deviceDelayedCacheBytesPerPage[id] : 0;
                delayedCacheBytesPerPage = std::max(0LL, delayedCacheBytesPerPage);
                long long linearBytesOnDevice = getDeviceLinearFixedBytes(id);
                long long rawPages = avail / kvBytesPerPage;
                if (rawPages <= 0) {
                    return (int)std::min<long long>(rawPages, INT_MAX);
                }

                int batchLimit = getCudaWarmupBatchLimit();
                auto runtimeReserveBytes = [&](long long activeBatch) -> long long {
                    if (activeBatch <= 0) {
                        return 0;
                    }
                    activeBatch = std::min<long long>(activeBatch, INT_MAX);
                    long long reserve = this->GetAutoWarmupCudaRuntimeReserveBytes(id, (int)activeBatch);
                    return std::max(0LL, reserve);
                };
                long long probeBatch = std::min<long long>(batchLimit, rawPages);
                if (linearBytesOnDevice <= 0 && runtimeReserveBytes(probeBatch) <= 0 &&
                    delayedCacheBytesPerPage <= 0) {
                    return (int)std::min<long long>(rawPages, INT_MAX);
                }

                long long low = 0, high = rawPages;
                while (low < high) {
                    long long mid = (low + high + 1) / 2;
                    long long activeBatch = std::min<long long>(batchLimit, mid);
                    __int128 need = (__int128)mid * kvBytesPerPage +
                                    (__int128)mid * delayedCacheBytesPerPage +
                                    (__int128)activeBatch * linearBytesOnDevice +
                                    (__int128)runtimeReserveBytes(activeBatch);
                    if (need <= avail) {
                        low = mid;
                    } else {
                        high = mid - 1;
                    }
                }
                if (low < rawPages) {
                    long long activeBatch = std::min<long long>(batchLimit, low);
                    long long runtimeReserve = runtimeReserveBytes(activeBatch);
                    printf("[Fastllm] AutoWarmup GPU %d: limit pages %lld -> %lld, reserve %.2f MB/request linear cache, %.2f MB/runtime cache up to batch %lld, %.2f MB/page delayed paged cache.\n",
                           id, rawPages, low, linearBytesOnDevice / 1e6,
                           runtimeReserve / 1e6, activeBatch,
                           delayedCacheBytesPerPage / 1e6);
                }
                return (int)std::min<long long>(low, INT_MAX);
            };
            if (deviceBytesPerPage.size() > 1) {
                // 多卡模式：对每张实际承载 token-growing cache 的卡分别限流，取最小值
                int maxPages = INT_MAX;
                bool hasUnusableCacheDevice = false;
                for (auto &it : deviceBytesPerPage) {
                    int id = it.first;
                    long long perPageOnDevice = it.second;
                    if (id >= 0 && id < (int)freeSizes.size() && id < (int)totalSizes.size()) {
                        long long reserved = (long long)(totalSizes[id] * (1.0 - fastllm::GetGpuMemRatio()));
                        long long rawAvail = freeSizes[id] - reserved;
                        long long runtimeHeadroom = getCudaRuntimeHeadroom(id, rawAvail);
                        long long servingReserve = std::max(
                            0LL, this->GetAutoWarmupCudaServingReserveBytes(id));
                        long long avail = rawAvail - runtimeHeadroom - servingReserve;
                        updateLinearAttentionBatchLimit(id, avail);
                        printf("[Fastllm] AutoWarmup GPU %d: free=%.2f GB, total=%.2f GB, reserved=%.2f GB, runtimeHeadroom=%.2f MB, servingReserve=%.2f MB, availForKV=%.2f GB, localKVPerPage=%.2f MB, tokenGrowingLayers=%d.\n",
                               id, freeSizes[id] / 1e9, totalSizes[id] / 1e9, reserved / 1e9,
                               runtimeHeadroom / 1e6, servingReserve / 1e6,
                               avail / 1e9, perPageOnDevice / 1e6,
                               deviceLayerCount.count(id) ? deviceLayerCount[id] : 0);
                        if (autoCalcPages && perPageOnDevice > 0) {
                            int pages = fitPagesWithLinearReserve(id, avail, perPageOnDevice);
                            maxPages = std::min(maxPages, pages);
                            hasUnusableCacheDevice = hasUnusableCacheDevice || pages <= 0;
                        } else if (autoCalcPages) {
                            maxPages = 0;
                            hasUnusableCacheDevice = true;
                        }
                    } else if (autoCalcPages) {
                        // Missing telemetry for a cache-bearing GPU must not make another
                        // GPU's positive budget look safe for the whole tensor-parallel cache.
                        maxPages = 0;
                        hasUnusableCacheDevice = true;
                    }
                }
                if (autoCalcPages && maxPages > 0 && maxPages < INT_MAX) {
                    fastllm::SetMaxTokens(maxPages * pageLen);
                    updatedPages = true;
                    calculatedMaxPages = maxPages;
                    printf("Auto set cache pages (multi-gpu): %d (tokens: %d).\n",
                           maxPages, maxPages * pageLen);
                    for (int id : deviceIds) {
                        if (id < (int)freeSizes.size() && id < (int)totalSizes.size()) {
                            long long rawAvail = freeSizes[id] - (long long)(totalSizes[id] * (1.0 - fastllm::GetGpuMemRatio()));
                            long long servingReserve = std::max(
                                0LL, this->GetAutoWarmupCudaServingReserveBytes(id));
                            long long avail = rawAvail - getCudaRuntimeHeadroom(id, rawAvail) -
                                              servingReserve;
                            int layers = deviceLayerCount.count(id) ? deviceLayerCount[id] : 0;
                            printf("  GPU %d: layers=%d, avail=%.2f GB.\n", id, layers, avail / 1e9);
                        }
                    }
                } else if (autoCalcPages) {
                    fallbackReason = hasUnusableCacheDevice ?
                        "at least one cache-bearing GPU has no usable KV budget after reserve." :
                        "multi-GPU page calculation did not find a cache-bearing GPU.";
                }
            } else {
                // 单卡模式：只看真正承载 paged KV cache 的设备
                long long cacheAvail = 0, cacheBytesPerPage = bytesPerPage;
                int cacheDeviceId = -1;
                if (!deviceBytesPerPage.empty()) {
                    cacheBytesPerPage = deviceBytesPerPage.begin()->second;
                    cacheDeviceId = deviceBytesPerPage.begin()->first;
                    if (cacheDeviceId < (int)freeSizes.size() && cacheDeviceId < (int)totalSizes.size()) {
                        long long reserved = (long long)(totalSizes[cacheDeviceId] * (1.0 - fastllm::GetGpuMemRatio()));
                        long long rawAvail = freeSizes[cacheDeviceId] - reserved;
                        long long runtimeHeadroom = getCudaRuntimeHeadroom(cacheDeviceId, rawAvail);
                        long long servingReserve = std::max(
                            0LL, this->GetAutoWarmupCudaServingReserveBytes(cacheDeviceId));
                        cacheAvail = rawAvail - runtimeHeadroom - servingReserve;
                        updateLinearAttentionBatchLimit(cacheDeviceId, cacheAvail);
                        printf("[Fastllm] AutoWarmup GPU %d: free=%.2f GB, total=%.2f GB, reserved=%.2f GB, runtimeHeadroom=%.2f MB, servingReserve=%.2f MB, availForKV=%.2f GB, kvPerPage=%.2f MB, tokenGrowingLayers=%d.\n",
                               cacheDeviceId, freeSizes[cacheDeviceId] / 1e9, totalSizes[cacheDeviceId] / 1e9,
                               reserved / 1e9, runtimeHeadroom / 1e6,
                               servingReserve / 1e6, cacheAvail / 1e9,
                               cacheBytesPerPage / 1e6,
                               deviceLayerCount.count(cacheDeviceId) ? deviceLayerCount[cacheDeviceId] : 0);
                    }
                }
                if (autoCalcPages && cacheAvail > 0 && cacheBytesPerPage > 0) {
                    int maxPages = fitPagesWithLinearReserve(cacheDeviceId, cacheAvail, cacheBytesPerPage);
                    if (maxPages > 0) {
                        fastllm::SetMaxTokens(maxPages * pageLen);
                        updatedPages = true;
                        calculatedMaxPages = maxPages;
                        printf("Auto set cache pages: %d (tokens: %d, avail: %.2f GB).\n",
                               maxPages, maxPages * pageLen, cacheAvail / 1e9);
                    }
                } else if (autoCalcPages) {
                    if (deviceBytesPerPage.empty()) {
                        fallbackReason = "no CUDA token-growing KV cache layer found.";
                    } else if (cacheBytesPerPage <= 0) {
                        fallbackReason = "kvPerPage <= 0.";
                    } else {
                        fallbackReason = "availForKV <= 0 after reserve and runtime headroom.";
                    }
                }
            }

            if (autoCalcPages && !updatedPages) {
                if (fallbackReason == "") {
                    fallbackReason = "auto page calculation did not produce a positive page count.";
                }
                printf("[Fastllm] AutoWarmup fallback to minimum cache pages: %d (tokens: %d). Reason: %s\n",
                       minPages, minPages * pageLen, fallbackReason.c_str());
            } else if (autoCalcPages && minPages > 0 &&
                       calculatedMaxPages <= minPages) {
                printf("[Fastllm] AutoWarmup note: calculated pages (%d) did not exceed minimum warmup pages (%d).\n",
                       calculatedMaxPages, minPages);
            }

            if ((!userSetMaxBatch || !autoCalcPages) &&
                autoLinearAttentionBatchLimit > 0) {
                int baseBatchLimit = getBaseBatchLimit();
                int limitedBatch = std::max(1, std::min(baseBatchLimit, autoLinearAttentionBatchLimit));
                if (limitedBatch < baseBatchLimit) {
                    this->maxBatch = limitedBatch;
                    int budgetPercent = std::max(
                        1, std::min(100,
                                    this->GetAutoWarmupLinearAttentionBatchBudgetPercent()));
                    printf("[Fastllm] AutoWarmup %s max_batch limited %d -> %d: fixed per-request cache %.2f MB plus model runtime buffers, targeted to <=%d%% of availForKV.\n",
                           autoCalcPages ? "auto" : "explicit-token safety",
                           baseBatchLimit, limitedBatch,
                           autoLinearAttentionBatchLimitBytes / 1e6,
                           budgetPercent);
                    if (autoLinearAttentionBatchLimitDevice >= 0) {
                        printf("  Limiting GPU: %d.\n",
                               autoLinearAttentionBatchLimitDevice);
                    }
                }
            }

            if (skipShortWarmupForward) {
                printf("[Fastllm] Step3.5 CUDA graph: skip AutoWarmup short decode forward.\n");
            } else {
                int warmupMaxBatch = 512;
                if (this->maxBatch > 0) {
                    warmupMaxBatch = this->maxBatch;
                }
                warmupMaxBatch = NormalizeMaxBatchByModelCapability(this, warmupMaxBatch);
                const int configuredWarmupMaxBatch = warmupMaxBatch;
                warmupMaxBatch = std::max(
                    1, std::min(warmupMaxBatch, fastllm::GetMaxTokens() / 128));
                if (warmupMaxBatch < configuredWarmupMaxBatch &&
                    this->ShouldEnforceAutoWarmupRuntimeBatchLimit()) {
                    // fitPagesWithLinearReserve() has already accounted for the
                    // per-request linear-attention state and model-specific CUDA
                    // runtime buffers (including Qwen3.5 MTP rollback snapshots).
                    // A smaller page result therefore also limits the number of
                    // requests that can safely be active at once.  Keep that
                    // validated limit after the later KV-cache recalibration;
                    // otherwise recalibration may grow the cache again while the
                    // scheduler still advertises the original maxBatch, leading
                    // to a runtime cudaMalloc OOM at higher concurrency.
                    this->maxBatch = warmupMaxBatch;
                    printf("[Fastllm] AutoWarmup runtime max_batch limited %d -> %d by the validated CUDA memory/KV budget.\n",
                           configuredWarmupMaxBatch, warmupMaxBatch);
                }
                printf("[Fastllm] AutoWarmup CUDA batch warmup up to %d.\n", warmupMaxBatch);
                int warmupTotalPages = pageLen > 0 ?
                    std::max(1, (fastllm::GetMaxTokens() + pageLen - 1) / pageLen) : 0;
                int warmupAddPrefillBatch = warmupTotalPages > 0 ?
                    std::max(1, std::min(warmupMaxBatch, warmupTotalPages * 4 / 5)) : warmupMaxBatch;

                std::vector<int> shortWarmupBatches;
                for (int batch = 1; batch < warmupMaxBatch; batch *= 2) {
                    shortWarmupBatches.push_back(batch);
                }
                if (shortWarmupBatches.empty() || shortWarmupBatches.back() != warmupMaxBatch) {
                    shortWarmupBatches.push_back(warmupMaxBatch);
                }

                for (int batch : shortWarmupBatches) {
                    runUniformBatchWarmup(batch, 1, false);
                }
                printf("[Fastllm] AutoWarmup CUDA sampling batch warmup at %d.\n", warmupMaxBatch);
                runUniformBatchWarmup(warmupMaxBatch, 1, true);
                int warmupMaxPrefillBatch = std::max(1, std::min(warmupMaxBatch, len));
                int warmupAddPrefillEffectiveBatch = std::max(1, std::min(warmupAddPrefillBatch, len));
                runSamplingPrefillWarmup(warmupMaxPrefillBatch, "max-batch");
                if (warmupAddPrefillEffectiveBatch != warmupMaxPrefillBatch) {
                    runSamplingPrefillWarmup(warmupAddPrefillBatch, "add-prefill");
                }

                // The full-batch prefill above materializes the real CUDA scratch
                // pool. It can be substantially larger than the small pre-page
                // warmup, especially for hybrid linear-attention models. Recheck
                // the actual free memory before allocating long-lived sampling
                // buffers and give memory back from the auto-sized KV cache when
                // necessary. Otherwise the page estimate can leave enough room on
                // paper while the following runtime-buffer allocations still OOM.
                auto shrinkCachePagesForRuntimeBuffers = [&]() {
                    if (!updatedPages || pageLen <= 0 || deviceBytesPerPage.empty()) {
                        return;
                    }

                    int currentPages = std::max(
                        1, (fastllm::GetMaxTokens() + pageLen - 1) / pageLen);
                    int calibratedPages = currentPages;
                    auto freeBeforeRuntime = FastllmCudaGetFreeSizes();
                    auto totalBeforeRuntime = FastllmCudaGetTotalSizes();
                    std::map<int, long long> deviceTargetFree;
                    std::map<int, long long> deviceRemovePages;

                    for (auto &it : deviceBytesPerPage) {
                        int id = it.first;
                        long long bytesPerPageOnDevice = it.second;
                        if (bytesPerPageOnDevice <= 0 || id < 0 ||
                            id >= (int)freeBeforeRuntime.size() ||
                            id >= (int)totalBeforeRuntime.size()) {
                            continue;
                        }

                        long long finalSafety = std::max(
                            128LL * 1024LL * 1024LL,
                            totalBeforeRuntime[id] / 200);
                        finalSafety = std::min(
                            finalSafety, 512LL * 1024LL * 1024LL);
                        long long targetFree =
                            (long long)(totalBeforeRuntime[id] *
                                        (1.0 - fastllm::GetGpuMemRatio())) +
                            finalSafety +
                            std::max(
                                0LL,
                                this->GetAutoWarmupCudaRuntimeReserveBytes(
                                    id, warmupMaxBatch)) +
                            std::max(
                                0LL,
                                this->GetAutoWarmupCudaServingReserveBytes(id));
                        deviceTargetFree[id] = targetFree;

                        long long deficit = targetFree - freeBeforeRuntime[id];
                        if (deficit <= 0) {
                            deviceRemovePages[id] = 0;
                            continue;
                        }
                        long long removePages =
                            (deficit + bytesPerPageOnDevice - 1) /
                            bytesPerPageOnDevice;
                        deviceRemovePages[id] = removePages;
                        long long devicePages = std::max<long long>(
                            std::max(1, minPages),
                            (long long)currentPages - removePages);
                        calibratedPages = std::min(
                            calibratedPages,
                            (int)std::min<long long>(devicePages, INT_MAX));
                    }

                    if (calibratedPages >= currentPages) {
                        return;
                    }

                    printf("[Fastllm] AutoWarmup shrink cache pages for CUDA runtime buffers: %d -> %d (tokens: %lld -> %lld).\n",
                           currentPages, calibratedPages,
                           (long long)currentPages * pageLen,
                           (long long)calibratedPages * pageLen);
                    for (auto &it : deviceBytesPerPage) {
                        int id = it.first;
                        if (id < 0 || id >= (int)freeBeforeRuntime.size() ||
                            id >= (int)totalBeforeRuntime.size()) {
                            continue;
                        }
                        printf("  GPU %d: freeBeforeRuntime=%.2f GB, targetFree=%.2f GB, localKVPerPage=%.2f MB, removePages=%lld.\n",
                               id, freeBeforeRuntime[id] / 1e9,
                               deviceTargetFree.count(id) ?
                                   deviceTargetFree[id] / 1e9 : 0.0,
                               it.second / 1e6,
                               deviceRemovePages.count(id) ?
                                   deviceRemovePages[id] : 0);
                    }

                    autoWarmupPagedCacheManager = nullptr;
                    ClearAllPagedCacheManagers();
                    fastllm::SetMaxTokens(calibratedPages * pageLen);
                    calculatedMaxPages = calibratedPages;
                    runUniformBatchWarmup(1, 1, false);
                    printCudaWarmupPoolStats(
                        "runtime-reserved paged cache allocation");
                };
                shrinkCachePagesForRuntimeBuffers();
                this->WarmupCudaRuntimeBuffers(warmupMaxBatch);
                printCudaWarmupPoolStats("batch and sampling warmup");
                if (updatedPages) {
                    // Model-specific serving paths may retain substantially more
                    // scratch than the generic batch warmup. Materialize that
                    // high-water mark before the last page calibration so the
                    // automatic KV budget observes its real CUDA-pool footprint.
                    this->WarmupCudaServingHighWaterBuffers();
                    printCudaWarmupPoolStats("serving high-water warmup");
                }

                auto calibrateCachePagesToGpuBudget =
                        [&](bool servingFootprintMaterialized) -> bool {
                    if (!updatedPages || pageLen <= 0 || deviceBytesPerPage.empty()) {
                        return false;
                    }
                    int currentPages = std::max(1, (fastllm::GetMaxTokens() + pageLen - 1) / pageLen);
                    auto freeAfterWarmup = FastllmCudaGetFreeSizes();
                    auto totalAfterWarmup = FastllmCudaGetTotalSizes();
                    long long targetPages = LLONG_MAX;
                    std::map<int, long long> deviceTargetPages;
                    std::map<int, long long> deviceTargetFree;
                    std::map<int, long long> deviceDelayedReservePerPage;

                    for (auto &it : deviceBytesPerPage) {
                        int id = it.first;
                        long long bytesPerPageOnDevice = it.second;
                        if (bytesPerPageOnDevice <= 0 ||
                            id < 0 || id >= (int)freeAfterWarmup.size() ||
                            id >= (int)totalAfterWarmup.size()) {
                            continue;
                        }

                        long long finalSafety =
                            std::max(128LL * 1024LL * 1024LL, totalAfterWarmup[id] / 200);
                        finalSafety = std::min(finalSafety, 512LL * 1024LL * 1024LL);
                        long long targetFree =
                            (long long)(totalAfterWarmup[id] * (1.0 - fastllm::GetGpuMemRatio())) +
                            finalSafety;
                        targetFree += std::max(
                            0LL,
                            this->GetAutoWarmupCudaRuntimeReserveBytes(id, warmupMaxBatch));
                        // Before model-specific serving resources exist, retain
                        // their estimated accounting reserve.  Once graphs and
                        // serving high-water buffers have been materialized,
                        // freeAfterWarmup already includes their real physical
                        // footprint; charging the estimate again would shrink KV
                        // twice for the same allocation.
                        if (!servingFootprintMaterialized) {
                            targetFree += std::max(
                                0LL,
                                this->GetAutoWarmupCudaServingReserveBytes(id));
                        }
                        long long delayedReservePerPage =
                            deviceDelayedCacheBytesPerPage.count(id) ? deviceDelayedCacheBytesPerPage[id] : 0;
                        if (servingFootprintMaterialized) {
                            // The provisional estimate allows one late KV layer.
                            // Release it only after verifying every local K/V
                            // manager has the full calibrated allocation. Extra
                            // model-specific caches (e.g. MTP) keep their reserve.
                            int allocatedLayers = 0;
                            for (int layer = 0; layer < block_cnt; ++layer) {
                                if (layerElementsPerToken[layer] <= 0) continue;
                                bool keyReady = false, valueReady = false;
                                for (bool isKey : {true, false}) {
                                    auto managers = this->GetPagedKVCacheManagers(layer, isKey);
                                    for (auto &entry : managers) {
                                        auto *manager = entry.second;
                                        if (entry.first == id && manager != nullptr &&
                                            manager->cudaData != nullptr &&
                                            manager->maxPages >= currentPages) {
                                            (isKey ? keyReady : valueReady) = true;
                                        }
                                    }
                                }
                                if (keyReady && valueReady) ++allocatedLayers;
                            }
                            if (allocatedLayers > 0 &&
                                allocatedLayers == deviceLayerCount[id]) {
                                delayedReservePerPage = std::max(0LL,
                                    this->GetAutoWarmupCudaAdditionalCacheBytesPerToken(id)) * pageLen;
                            }
                        }
                        delayedReservePerPage = std::max(0LL, delayedReservePerPage);
                        long long bytesPerFinalPage = bytesPerPageOnDevice + delayedReservePerPage;
                        if (bytesPerFinalPage <= 0) {
                            continue;
                        }
                        __int128 freedCurrentCacheBytes =
                            (__int128)currentPages * bytesPerPageOnDevice;
                        __int128 finalPageBudget =
                            (__int128)freeAfterWarmup[id] + freedCurrentCacheBytes - targetFree;
                        long long pages = finalPageBudget > 0 ?
                            (long long)(finalPageBudget / bytesPerFinalPage) : 0;
                        pages = std::min<long long>(
                            pages, INT_MAX / std::max(1, pageLen));
                        deviceTargetPages[id] = pages;
                        deviceTargetFree[id] = targetFree;
                        deviceDelayedReservePerPage[id] = delayedReservePerPage;
                        targetPages = std::min(targetPages, pages);
                    }

                    if (targetPages == LLONG_MAX) {
                        return false;
                    }

                    long long calibratedPagesLong = std::max(1LL, targetPages);
                    int calibratedPages = (int)calibratedPagesLong;
                    if (calibratedPages == currentPages) {
                        return false;
                    }

                    printf("[Fastllm] AutoWarmup calibrate cache pages by %s GPU budget: %d -> %d (tokens: %lld -> %lld).\n",
                           servingFootprintMaterialized ?
                               "materialized CUDA serving" : "post-warmup",
                           currentPages, calibratedPages,
                           (long long)currentPages * pageLen,
                           (long long)calibratedPages * pageLen);
                    for (auto &it : deviceBytesPerPage) {
                        int id = it.first;
                        if (id < 0 || id >= (int)freeAfterWarmup.size() ||
                            id >= (int)totalAfterWarmup.size()) {
                            continue;
                        }
                        long long pages = deviceTargetPages.count(id) ? deviceTargetPages[id] : 0;
                        long long targetFree = deviceTargetFree.count(id) ? deviceTargetFree[id] : 0;
                        long long delayedReservePerPage = deviceDelayedReservePerPage.count(id) ?
                            deviceDelayedReservePerPage[id] : 0;
                        printf("  GPU %d: freeAfterWarmup=%.2f GB, targetFree=%.2f GB, localKVPerPage=%.2f MB, delayedPagedReserve=%.2f MB/page, pageLimit=%lld.\n",
                               id, freeAfterWarmup[id] / 1e9, targetFree / 1e9,
                               it.second / 1e6, delayedReservePerPage / 1e6, pages);
                    }

                    if (servingFootprintMaterialized) {
                        // CUDA graphs and slot pools may embed pointers owned by
                        // the provisional paged cache. Destroy them before the
                        // manager so no stale address survives the resize.
                        this->ResetCudaServingForKvCacheResize();
                    }
                    autoWarmupPagedCacheManager = nullptr;
                    ClearAllPagedCacheManagers();
                    fastllm::SetMaxTokens(calibratedPages * pageLen);
                    calculatedMaxPages = calibratedPages;
                    runUniformBatchWarmup(1, 1, false);
                    printCudaWarmupPoolStats("calibrated paged cache allocation");
                    return true;
                };
                calibrateCachePagesToGpuBudget(false);

                // CUDA Graph capture must see real page-backed pointers, so use
                // the current cache as a provisional first stage.  Its measured
                // footprint then replaces the estimate above.  If the resulting
                // page count changes, the model reset hook destroys every object
                // referencing the old cache and a second capture binds the final
                // allocation.
                if (updatedPages) {
                    autoWarmupPagedCacheManager = nullptr;
                    bool servingFootprintMaterialized =
                        this->MaterializeCudaServingForFinalKvCalibration();
                    if (servingFootprintMaterialized) {
                        printCudaWarmupPoolStats(
                            "materialized CUDA serving before final KV calibration");
                        bool resizedForServing =
                            calibrateCachePagesToGpuBudget(true);
                        if (resizedForServing) {
                            autoWarmupPagedCacheManager = nullptr;
                            if (!this->MaterializeCudaServingForFinalKvCalibration()) {
                                throw std::runtime_error(
                                    "CUDA serving resources could not be rebuilt "
                                    "after final KV-cache calibration.");
                            }
                            printCudaWarmupPoolStats(
                                "final CUDA serving recapture");
                        }
                    }
                }
            }
#endif
        }
        printf("finish.\n");

        auto *pcm = autoWarmupPagedCacheManager != nullptr ?
            autoWarmupPagedCacheManager : this->GetPagedKVCacheManager(this->kvCacheId, true);
        if (pcm != nullptr) {
            int totalPages = pcm->maxPages;
            int cachePageLen = pcm->pageLen;
            this->tokensLimit = totalPages * cachePageLen;
            this->promptLimit = (totalPages * 4 / 5) * cachePageLen;
            {
                int mBatch = 512;
                if (this->maxBatch > 0) {
                    mBatch = this->maxBatch;
                }
                mBatch = NormalizeMaxBatchByModelCapability(this, mBatch);
                mBatch = std::max(1, std::min(mBatch, this->tokensLimit / 128));
                printf("[Fastllm] KV Cache Token limit: %d tokens (totalPages=%d, pageLen=%d).\n", this->tokensLimit, totalPages, cachePageLen);
                printf("[Fastllm] AddPrefill Pages limit: %d pages (80%% of %d).\n", totalPages * 4 / 5, totalPages);
                printf("[Fastllm] Batch limit: %d.\n", mBatch);
            }
        } else if (fastllm::GetMaxTokens() > 0) {
            int totalPages = (fastllm::GetMaxTokens() + pageLen - 1) / pageLen;
            int cachePageLen = pageLen;
            this->tokensLimit = totalPages * cachePageLen;
            this->promptLimit = (totalPages * 4 / 5) * cachePageLen;
            int mBatch = 512;
            if (this->maxBatch > 0) {
                mBatch = this->maxBatch;
            }
            mBatch = NormalizeMaxBatchByModelCapability(this, mBatch);
            mBatch = std::max(1, std::min(mBatch, this->tokensLimit / 128));
            printf("[Fastllm] KV Cache Token limit: %d tokens (totalPages=%d, pageLen=%d).\n", this->tokensLimit, totalPages, cachePageLen);
            printf("[Fastllm] AddPrefill Pages limit: %d pages (80%% of %d).\n", totalPages * 4 / 5, totalPages);
            printf("[Fastllm] Batch limit: %d.\n", mBatch);
        }
    }
}
