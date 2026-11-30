#include "vectors.h"
#include "input.h"
#include <unicode/uchar.h>
#include <unicode/locid.h>
#include <unicode/normalizer2.h>
#include <unicode/unistr.h>
#include <fstream>
#include <unordered_map>
#include <sentencepiece_processor.h>
namespace serving {
namespace {
using US = icu::UnicodeString;
std::string utf(const US &s) {
    std::string r;
    s.toUTF8String(r);
    return r;
}
bool chinese(int c) {
    return (c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x20000 && c <= 0x2a6df) ||
           (c >= 0x2a700 && c <= 0x2ebef) || (c >= 0xf900 && c <= 0xfaff) || (c >= 0x2f800 && c <= 0x2fa1f);
}
} // namespace
struct VectorEncoder::Impl {
    Json single, pair;
    std::unique_ptr<ModelInput> bpe;
    std::unique_ptr<sentencepiece::SentencePieceProcessor> sp;
    std::unordered_map<std::string, int> vocab;
    int unk = 0, wordLimit = 100;
    bool lower = false, accents = false, cjk = true, clean = true;
    std::string prefix;
    explicit Impl(const std::string &path) {
        auto tokenizer = readJson(path + "/tokenizer.json");
        auto &m = tokenizer.at("model");
        if (m.at("type") == "BPE")
            bpe = std::make_unique<ModelInput>(path, 0);
        else if (m.at("type") == "WordPiece") {
            for (auto &[k, v] : m.at("vocab").items())
                vocab.emplace(k, v.get<int>());
            unk = vocab.at(m.at("unk_token").get<std::string>());
            prefix = m.value("continuing_subword_prefix", "##");
            wordLimit = m.value("max_input_chars_per_word", 100);
            auto n = tokenizer.at("normalizer");
            if (n.at("type") != "BertNormalizer" ||
                tokenizer.at("pre_tokenizer").at("type") != "BertPreTokenizer")
                throw std::runtime_error("Unsupported WordPiece normalizer");
            lower = n.value("lowercase", false);
            accents = n["strip_accents"].is_null() ? lower : n["strip_accents"].get<bool>();
            cjk = n.value("handle_chinese_chars", true);
            clean = n.value("clean_text", true);
        } else if (m.at("type") == "Unigram") {
            sp = std::make_unique<sentencepiece::SentencePieceProcessor>();
            auto status = sp->Load(path + "/sentencepiece.bpe.model");
            if (!status.ok())
                status = sp->Load(path + "/tokenizer.model");
            if (!status.ok())
                throw std::runtime_error(status.ToString());
            for (auto &t : m.at("vocab")) {
                int id = int(vocab.size());
                vocab.emplace(t[0].get<std::string>(), id);
            }
            unk = m.at("unk_id");
        } else
            throw std::runtime_error("Unsupported encoder tokenizer");
        auto p = tokenizer.at("post_processor");
        if (p.value("type", "") == "TemplateProcessing") {
            auto plan = [&](const char *name) {
                Json result = Json::array();
                for (const auto &node : p.at(name)) {
                    if (node.contains("Sequence"))
                        result.push_back(node.at("Sequence").at("id"));
                    else
                        for (const auto &id : p.at("special_tokens")
                                                  .at(node.at("SpecialToken").at("id").get<std::string>())
                                                  .at("ids"))
                            result.push_back(id);
                }
                return result;
            };
            single = plan("single");
            pair = plan("pair");
        } else if (p.value("type", "") == "RobertaProcessing" || p.value("type", "") == "BertProcessing") {
            auto cls = p.at("cls").at(1), sep = p.at("sep").at(1);
            single = Json::array({cls, "A", sep});
            pair = single;
            if (p.at("type") == "RobertaProcessing")
                pair.push_back(sep);
            pair.push_back("B");
            pair.push_back(sep);
        } else
            throw std::runtime_error("Unsupported encoder post-processor");
    }
    std::vector<int> words(const std::string &text) const {
        if (bpe)
            return bpe->encode(text);
        std::vector<int> out;
        if (sp) {
            std::vector<std::string> pieces;
            auto status = sp->Encode(text, &pieces);
            if (!status.ok())
                throw Error(400, status.ToString());
            for (auto &p : pieces) {
                auto it = vocab.find(p);
                out.push_back(it == vocab.end() ? unk : it->second);
            }
            return out;
        }
        US orig = US::fromUTF8(text), normalized;
        for (int i = 0; i < orig.length();) {
            UChar32 c = orig.char32At(i);
            i += U16_LENGTH(c);
            if (u_isUWhiteSpace(c)) {
                normalized.append(' ');
                continue;
            }
            if (clean && (c == 0 || c == 0xfffd || u_iscntrl(c) || u_charType(c) == U_FORMAT_CHAR))
                continue;
            if (cjk && chinese(c))
                normalized.append(' ');
            normalized.append(c);
            if (cjk && chinese(c))
                normalized.append(' ');
        }
        if (lower)
            normalized.toLower(icu::Locale::getRoot());
        if (accents) {
            UErrorCode s = U_ZERO_ERROR;
            auto n = icu::Normalizer2::getNFDInstance(s)->normalize(normalized, s);
            if (U_FAILURE(s))
                throw std::runtime_error(u_errorName(s));
            normalized.remove();
            for (int i = 0; i < n.length();) {
                auto c = n.char32At(i);
                i += U16_LENGTH(c);
                if (u_charType(c) != U_NON_SPACING_MARK)
                    normalized.append(c);
            }
        }
        auto word = [&](const US &w) {
            if (w.isEmpty())
                return;
            if (w.countChar32() > wordLimit) {
                out.push_back(unk);
                return;
            }
            size_t startSize = out.size();
            for (int start = 0; start < w.length();) {
                int end = w.length();
                for (; end > start; end = w.moveIndex32(end, -1)) {
                    auto key = (start ? prefix : "") + utf(w.tempSubStringBetween(start, end));
                    auto it = vocab.find(key);
                    if (it != vocab.end()) {
                        out.push_back(it->second);
                        break;
                    }
                }
                if (end == start) {
                    out.resize(startSize);
                    out.push_back(unk);
                    return;
                }
                start = end;
            }
        };
        US current;
        for (int i = 0; i < normalized.length();) {
            auto c = normalized.char32At(i);
            i += U16_LENGTH(c);
            bool punct = u_ispunct(c) || (c < 128 && ((c >= 33 && c <= 47) || (c >= 58 && c <= 64) ||
                                                      (c >= 91 && c <= 96) || (c >= 123 && c <= 126)));
            if (c == ' ' || punct) {
                word(current);
                current.remove();
                if (punct)
                    word(US(c));
            } else
                current.append(c);
        }
        word(current);
        return out;
    }
};
VectorEncoder::VectorEncoder(const std::string &path) : impl(new Impl(path)) {}
VectorEncoder::~VectorEncoder() = default;
std::vector<int> VectorEncoder::encode(const std::string &a, const std::string *b, int maxLength) const {
    auto x = impl->words(a);
    auto y = b ? impl->words(*b) : std::vector<int>{};
    auto plan = b ? impl->pair : impl->single;
    size_t reserved =
        std::count_if(plan.begin(), plan.end(), [](const Json &j) { return j.is_number_integer(); });
    if (maxLength < int(reserved))
        throw Error(400, "Encoder context too short");
    while (x.size() + y.size() > size_t(maxLength) - reserved) {
        if (y.size() >= x.size())
            y.pop_back();
        else
            x.pop_back();
    }
    std::vector<int> result;
    for (const auto &op : plan) {
        if (op.is_number_integer())
            result.push_back(op.get<int>());
        else {
            const auto &ids = op == "A" ? x : y;
            result.insert(result.end(), ids.begin(), ids.end());
        }
    }
    return result;
}
} // namespace serving
