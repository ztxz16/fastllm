#include "input.h"
#include <minja/minja.hpp>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <array>
#include <fstream>
#include <list>
#include <map>
#include <string_view>
#include <mutex>
#include <queue>
#include <unordered_map>

namespace serving {
namespace {
using UString = icu::UnicodeString;
std::string utf8(const UString &in) {
    std::string out;
    in.toUTF8String(out);
    return out;
}
void checked(UErrorCode status) {
    if (U_FAILURE(status))
        throw std::runtime_error(u_errorName(status));
}
uint64_t pairKey(int a, int b) {
    return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
}
struct Merge {
    int rank, result;
};
struct SpecialNode {
    std::map<unsigned char, size_t> next;
    int id = -1;
};
} // namespace
struct ModelInput::Impl {
    std::unordered_map<std::string, int> vocab;
    std::unordered_map<uint64_t, Merge> merges;
    std::unordered_map<int, std::string> pieces;
    std::array<int, 256> bytes;
    std::vector<SpecialNode> specials{1};
    size_t longestSpecial = 0;

    struct History {
        std::string text;
        std::vector<int> tokens;
        // Raw byte end and encoded token count immediately after an added token.
        std::vector<std::pair<size_t, size_t>> boundaries;
        size_t charge() const {
            return sizeof(*this) + text.capacity() + tokens.capacity() * sizeof(int) +
                   boundaries.capacity() * sizeof(boundaries.front());
        }
    };
    // Named sessions and anonymous rendered prompts have separate key spaces.
    using Key = std::pair<bool, std::string_view>;
    struct Entry {
        std::string session;
        std::shared_ptr<const History> history;
        Key key() const {
            return {!session.empty(), session.empty() ? history->text : session};
        }
        size_t charge() const {
            return history->charge() + session.capacity() + 256;
        }
    };
    using Entries = std::list<Entry>;
    std::mutex historyMutex;
    Entries recent;
    // Index views refer to immutable strings in the list. Erase the index before its entry.
    std::map<Key, Entries::iterator> index;
    const size_t budget, entryLimit;
    size_t historyBytes = 0;

    std::array<std::shared_ptr<const History>, 2> previous(const std::string &session, const std::string &text) {
        std::array<std::shared_ptr<const History>, 2> candidates{};
        const Key key{!session.empty(), session.empty() ? text : session};
        std::lock_guard<std::mutex> lock(historyMutex);
        auto it = index.lower_bound(key);
        if (it != index.end() && it->first == key) {
            recent.splice(recent.begin(), recent, it->second);
            candidates[0] = it->second->history;
        } else if (session.empty()) {
            // A longest common prefix must occur in one of the two lexicographic neighbors.
            if (it != index.end() && !it->first.first)
                candidates[0] = it->second->history;
            if (it != index.begin())
                candidates[1] = std::prev(it)->second->history;
        }
        return candidates;
    }
    void erase(Entries::iterator it) {
        historyBytes -= it->charge();
        index.erase(it->key());
        recent.erase(it);
    }
    void remember(const std::string &session, std::shared_ptr<const History> next) {
        Entry entry{session, std::move(next)};
        if (entry.history->charge() > entryLimit || entry.charge() > budget)
            return;
        std::lock_guard<std::mutex> lock(historyMutex);
        auto old = index.find(entry.key());
        if (old != index.end())
            erase(old->second);
        recent.push_front(std::move(entry));
        auto it = recent.begin();
        try {
            index.emplace(it->key(), it);
        } catch (...) {
            recent.erase(it);
            throw;
        }
        historyBytes += it->charge();
        while (historyBytes > budget || recent.size() > 2048)
            erase(std::prev(recent.end()));
    }
    std::vector<std::unique_ptr<icu::RegexPattern>> splits;
    const icu::Normalizer2 *normalizer = nullptr;
    std::shared_ptr<minja::TemplateNode> chat;
    Json defaults = Json::object();
    bool ignoreMerges = false;

    Impl(const std::string &path, size_t cacheBytes)
        : budget(cacheBytes), entryLimit(std::min<size_t>(cacheBytes, 8ULL << 20)) {
        auto tokenizer = readJson(path + "/tokenizer.json");
        auto &bpe = tokenizer.at("model");
        if (bpe.at("type") != "BPE" || tokenizer.at("decoder").at("type") != "ByteLevel" ||
            (bpe.contains("continuing_subword_prefix") && !bpe["continuing_subword_prefix"].is_null() &&
             bpe["continuing_subword_prefix"] != "") ||
            bpe.value("byte_fallback", false))
            throw std::runtime_error("Unsupported tokenizer: expected ByteLevel BPE");
        ignoreMerges = bpe.value("ignore_merges", false);
        std::unordered_map<int, unsigned char> inverse;
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            int cp = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : extra++;
            inverse.emplace(cp, b);
            bytes[b] = bpe.at("vocab").at(utf8(UString(UChar32(cp))));
        }
        for (auto &[key, value] : bpe.at("vocab").items()) {
            vocab.emplace(key, value.get<int>());
            auto chars = UString::fromUTF8(key);
            std::string raw;
            for (int i = 0; i < chars.length();) {
                auto cp = chars.char32At(i);
                i += U16_LENGTH(cp);
                auto it = inverse.find(cp);
                if (it == inverse.end()) {
                    raw = key;
                    break;
                }
                raw.push_back(char(it->second));
            }
            pieces.emplace(value.get<int>(), std::move(raw));
        }
        int rank = 0;
        for (auto &entry : bpe.at("merges")) {
            std::string a, b;
            if (entry.is_array()) {
                a = entry.at(0);
                b = entry.at(1);
            } else {
                auto line = entry.get<std::string>();
                auto mid = line.find(' ');
                if (mid == std::string::npos)
                    throw std::runtime_error("Invalid BPE merge");
                a = line.substr(0, mid);
                b = line.substr(mid + 1);
            }
            merges.emplace(pairKey(vocab.at(a), vocab.at(b)), Merge{rank++, vocab.at(a + b)});
        }
        for (auto &token : tokenizer.at("added_tokens")) {
            auto str = token.at("content").get<std::string>();
            if (str.empty() || token.value("lstrip", false) || token.value("rstrip", false) ||
                token.value("single_word", false))
                throw std::runtime_error("Unsupported added-token boundary flags");
            longestSpecial = std::max(longestSpecial, str.size());
            size_t pos = 0;
            for (unsigned char c : str) {
                auto [it, inserted] = specials[pos].next.emplace(c, specials.size());
                pos = it->second;
                if (inserted)
                    specials.emplace_back();
            }
            specials[pos].id = token.at("id");
            pieces[specials[pos].id] = str;
        }
        UErrorCode status = U_ZERO_ERROR;
        auto norm = tokenizer["normalizer"];
        if (norm.is_object() && norm.value("type", "") == "NFC")
            normalizer = icu::Normalizer2::getNFCInstance(status);
        else if (!norm.is_null() && !(norm.value("type", "") == "Sequence" && norm.at("normalizers").empty()))
            throw std::runtime_error("Unsupported tokenizer normalizer");
        checked(status);
        auto stages = tokenizer.at("pre_tokenizer");
        auto chain =
            stages.value("type", "") == "Sequence" ? stages.at("pretokenizers") : Json::array({stages});
        for (const auto &stage : chain) {
            if (stage.at("type") == "ByteLevel" && !stage.value("add_prefix_space", true) &&
                !stage.value("use_regex", true))
                continue;
            if (stage.at("type") != "Split" || stage.at("behavior") != "Isolated" ||
                stage.value("invert", false))
                throw std::runtime_error("Unsupported ByteLevel pre-tokenizer");
            auto regex = stage.at("pattern").at("Regex").get<std::string>();
            splits.emplace_back(icu::RegexPattern::compile(UString::fromUTF8(regex), 0, status));
            checked(status);
        }
        auto config = readJson(path + "/tokenizer_config.json");
        for (auto &[key, value] : config.items()) {
            if (key.size() >= 6 && key.substr(key.size() - 6) == "_token")
                defaults[key] = value.is_object() ? value.at("content") : value;
        }
        std::string source;
        if (std::ifstream(path + "/chat_template.jinja"))
            source = readFile(path + "/chat_template.jinja");
        else if (config.contains("chat_template") && config["chat_template"].is_string())
            source = config["chat_template"];
        if (!source.empty())
            chat = minja::Parser::parse(source, {true, true, false});
    }

    void encodePiece(const std::string &s, std::vector<int> &out) const {
        if (s.empty())
            return;
        struct Node {
            int id, prev, next;
        };
        struct Candidate {
            int rank, pos, right, result;
            bool operator<(const Candidate &o) const {
                return std::tie(rank, pos) > std::tie(o.rank, o.pos);
            }
        };
        std::vector<Node> nodes;
        std::priority_queue<Candidate> queue;
        nodes.reserve(s.size());
        for (unsigned char c : s) {
            int i = int(nodes.size());
            nodes.push_back({bytes[c], i - 1, i + 1});
        }
        nodes.back().next = -1;
        auto enqueue = [&](int i) {
            if (i < 0 || nodes[i].next < 0)
                return;
            int j = nodes[i].next;
            auto it = merges.find(pairKey(nodes[i].id, nodes[j].id));
            if (it != merges.end())
                queue.push({it->second.rank, i, j, it->second.result});
        };
        if (ignoreMerges) {
            // Look up the byte-level vocabulary spelling, including non-ASCII bytes.
            static const auto symbols = [] {
                std::array<std::string, 256> chars;
                int extra = 256;
                for (int b = 0; b < 256; b++)
                    chars[b] = utf8(UString(
                        UChar32((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : extra++)));
                return chars;
            }();
            std::string key;
            for (unsigned char c : s)
                key += symbols[c];
            auto it = vocab.find(key);
            if (it != vocab.end()) {
                out.push_back(it->second);
                return;
            }
        }
        for (size_t i = 0; i < nodes.size(); ++i)
            enqueue(int(i));
        while (!queue.empty()) {
            auto c = queue.top();
            queue.pop();
            auto &a = nodes[c.pos];
            auto &b = nodes[c.right];
            if (a.id < 0 || b.id < 0 || a.next != c.right)
                continue;
            const auto it = merges.find(pairKey(a.id, b.id));
            if (it == merges.end() || it->second.rank != c.rank)
                continue;
            a.id = c.result;
            a.next = b.next;
            b.id = -1;
            if (a.next >= 0)
                nodes[a.next].prev = c.pos;
            enqueue(a.prev);
            enqueue(c.pos);
        }
        for (int i = 0; i >= 0; i = nodes[i].next)
            out.push_back(nodes[i].id);
    }

    void plain(const std::string &s, std::vector<int> &out) const {
        if (s.empty())
            return;
        UErrorCode status = U_ZERO_ERROR;
        UString str = UString::fromUTF8(s);
        if (normalizer) {
            str = normalizer->normalize(str, status);
            checked(status);
        }
        std::vector<UString> spans{str};
        for (const auto &pat : splits) {
            std::vector<UString> next;
            for (const auto &part : spans) {
                std::unique_ptr<icu::RegexMatcher> match(pat->matcher(part, status));
                checked(status);
                int start = 0;
                while (match->find(status)) {
                    int a = match->start(status), b = match->end(status);
                    if (start < a)
                        next.emplace_back(part, start, a - start);
                    if (b > a)
                        next.emplace_back(part, a, b - a);
                    start = b;
                }
                checked(status);
                if (start < part.length())
                    next.emplace_back(part, start, part.length() - start);
            }
            spans.swap(next);
        }
        for (const auto &part : spans)
            encodePiece(utf8(part), out);
    }
};
ModelInput::ModelInput(const std::string &p, size_t cacheBytes) : impl(new Impl(p, cacheBytes)) {}
ModelInput::~ModelInput() = default;
std::string ModelInput::render(Json vars) const {
    if (!impl->chat)
        throw Error(422, "Checkpoint has no native chat template");
    Json args = impl->defaults;
    args.update(vars);
    auto context = minja::Context::make(minja::Value(args));
    context->set("capitalize", minja::Value::callable([](const auto &, minja::ArgumentsValue &args) {
                     auto s = UString::fromUTF8(args.args.at(0).get<std::string>());
                     s.toLower();
                     if (s.length())
                         s.replace(0, U16_LENGTH(s.char32At(0)), UString(u_toupper(s.char32At(0))));
                     return minja::Value(utf8(s));
                 }));
    context->set("safe", minja::Value::callable(
                             [](const auto &, minja::ArgumentsValue &args) { return args.args.at(0); }));
    context->set("dict", minja::Value::callable([](const auto &, minja::ArgumentsValue &args) {
                     if (args.args.size() > 1)
                         throw std::invalid_argument("dict expects at most one input mapping");
                     auto copy = minja::Value::object();
                     if (!args.args.empty())
                         for (auto key : args.args[0].keys())
                             copy.set(key, args.args[0].at(key));
                     for (auto &kv : args.kwargs)
                         copy.set(kv.first, kv.second);
                     return copy;
                 }));
    // Template macros capture their defining context. Break request-local cycles on success and error.
    struct Reset {
        decltype(context) &ctx;
        ~Reset() {
            for (auto key : ctx->keys())
                ctx->set(key, minja::Value());
        }
    } reset{context};
    return impl->chat->render(context);
}
std::vector<int> ModelInput::encode(const std::string &s, const std::string &session) const {
    std::vector<int> tokens;
    size_t start = 0;
    std::shared_ptr<Impl::History> next;
    if (impl->budget && s.size() <= impl->entryLimit && session.size() <= 512) {
        std::shared_ptr<const Impl::History> prev;
        size_t common = 0;
        for (const auto &candidate : impl->previous(session, s)) {
            if (!candidate)
                continue;
            auto mismatch = std::mismatch(s.begin(), s.end(), candidate->text.begin(), candidate->text.end());
            size_t matched = mismatch.first - s.begin();
            if (matched == s.size() && matched == candidate->text.size())
                return candidate->tokens;
            if (matched > common) {
                common = matched;
                prev = candidate;
            }
        }
        next = std::make_shared<Impl::History>();
        if (prev && impl->longestSpecial && common >= impl->longestSpecial) {
            // Leave enough lookahead to exclude a longer added token crossing the boundary.
            size_t safe = common - impl->longestSpecial + 1;
            auto end = std::upper_bound(prev->boundaries.begin(), prev->boundaries.end(), safe,
                [](size_t offset, const auto &boundary) { return offset < boundary.first; });
            if (end != prev->boundaries.begin()) {
                next->boundaries.assign(prev->boundaries.begin(), end);
                auto last = next->boundaries.back();
                start = last.first;
                tokens.assign(prev->tokens.begin(), prev->tokens.begin() + last.second);
            }
        }
    }
    for (size_t i = start; i < s.size();) {
        size_t pos = 0, end = i;
        int id = -1;
        for (size_t j = i; j < s.size(); ++j) {
            auto it = impl->specials[pos].next.find(static_cast<unsigned char>(s[j]));
            if (it == impl->specials[pos].next.end())
                break;
            pos = it->second;
            if (impl->specials[pos].id >= 0) {
                id = impl->specials[pos].id;
                end = j + 1;
            }
        }
        if (id < 0) {
            ++i;
            continue;
        }
        impl->plain(s.substr(start, i - start), tokens);
        tokens.push_back(id);
        i = start = end;
        if (next) {
            next->boundaries.emplace_back(end, tokens.size());
            if (s.size() + tokens.size() * sizeof(int) + next->charge() > impl->entryLimit)
                next.reset();
        }
    }
    impl->plain(s.substr(start), tokens);
    if (next && s.size() + tokens.size() * sizeof(int) + next->charge() <= impl->entryLimit) {
        next->text = s;
        next->tokens = tokens;
        impl->remember(session, std::move(next));
    }
    return tokens;
}
std::string ModelInput::decode(int id) const {
    return impl->pieces.at(id);
}
} // namespace serving
