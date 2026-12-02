#include "models/mimo_tool_grammar.h"
#include <iostream>
#include <random>
#include <stdexcept>

using fastllm::MimoToolGrammar;
static void Check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
// Compare the indexed mask with the independent byte-walking token API.
// Include marker fragments, all byte values, duplicate text, empty padding,
// and stop tokens whose spelling would otherwise be accepted or rejected.
static void CheckIndexedMasks() {
    auto tokens = std::make_shared<std::vector<std::string>>();
    for (int c = 0; c < 256; ++c) tokens->push_back(std::string(1, char(c)));
    for (const auto &text : {"<tool_call>", "<think>", "</think><tool_call>",
            "<function=A>", "</parameter></function></tool_call>", "function=A>",
            "tool_call><function=B>", "parameter>x</function>", "A>", ">abc", "abc", "abc", ""})
        tokens->push_back(text);
    std::mt19937 random(20261028);
    const std::string alphabet = "<>/thinktool_callfunctionparameter=ABxyz \n\t";
    for (int i = 0; i < 512; ++i) {
        std::string text;
        for (int j = 0, n = 1 + random() % 20; j < n; ++j) text += alphabet[random() % alphabet.size()];
        tokens->push_back(text);
    }
    const int emptyStop = tokens->size();
    tokens->resize(tokens->size() + 37);
    auto indexed = std::make_shared<fastllm::MimoToolVocabulary>(tokens);
    const std::set<int> stops = {int('x'), int('<'), emptyStop, -1, int(tokens->size()) + 3};
    const std::map<std::string, std::vector<std::string>> tools = {{"A", {"x"}}, {"B", {}}};
    const std::vector<std::string> paths = {
        "text<think>example <tool_call> ignored</think>more",
        "<tool_call>\n<function=A><parameter=x>raw < 3</parameter></function></tool_call>",
        "<tool_call> <function= B ></function> </tool_call><tool_call>",
        "<tool_call><function=A><parameter=x>x</function>", "<tool_call><function=Unknown>"};
    for (bool required : {false, true}) for (bool single : {false, true}) {
        MimoToolGrammar grammar(tools, required, single);
        grammar.Bind(indexed, stops);
        grammar.Bind(tokens, stops); // Both overloads recognize the same binding.
        std::set<int> visited;
        auto check = [&](int state) {
            if (state < 0 || !visited.insert(state).second) return;
            auto mask = grammar.Mask(state);
            const auto compiled = grammar.Compile(state);
            const auto &program = *compiled.first;
            const int words = (program.vocab + 31) / 32;
            const uint32_t *deviceMask = program.masks.data() + (size_t)program.maskIds[compiled.second] * words;
            Check(std::equal(mask->begin(), mask->end(), deviceMask), "compiled mask differs from CPU");
            for (int token = 0; token < program.vocab; ++token) {
                int next = compiled.second;
                if (!(deviceMask[token / 32] & (uint32_t(1) << (token % 32)))) next = -1;
                else if (!program.stopTokens[token])
                    for (int i = program.tokenOffsets[token]; i < program.tokenOffsets[token+1] && next >= 0; ++i)
                        next = program.transitions[(size_t)next * 256 + program.tokenBytes[i]];
                const int cpuNext = grammar.AdvanceToken(state, token);
                Check((next < 0) == (cpuNext < 0), "compiled transition legality differs");
                if (cpuNext >= 0) Check(next == grammar.Compile(cpuNext).second, "compiled transition state differs");
            }
            for (int id = 0; id < (int)tokens->size(); ++id)
                Check(bool(((*mask)[id / 32] >> (id % 32)) & 1) == (grammar.AdvanceToken(state, id) >= 0),
                      "indexed mask differs from byte-walking oracle");
            for (size_t id = tokens->size(); id < mask->size() * 32; ++id)
                Check((((*mask)[id / 32] >> (id % 32)) & 1) == 0, "unused mask bits must be zero");
        };
        check(0);
        for (const auto &path : paths) {
            int state = 0;
            for (char c : path) {
                state = grammar.Advance(state, std::string(1, c));
                if (state < 0) break;
                check(state);
            }
        }
        MimoToolGrammar sibling(tools, required, single); sibling.Bind(indexed, stops);
        int otherState = sibling.Advance(0, "<tool_call><function=B>");
        Check(otherState >= 0 && sibling.Compile(otherState).first == grammar.Compile(0).first,
              "requests using the same grammar must share compiled tables");
        bool changed = false;
        try { grammar.Bind(indexed, {}); } catch (const std::logic_error &) { changed = true; }
        Check(changed, "bound stop policy cannot change");
    }
}

int main() {
    try {
        CheckIndexedMasks();
        const std::map<std::string, std::vector<std::string>> tools = {
            {"Bash", {"command", "description"}}, {"Read", {"path"}}, {"Ping", {}}};
        MimoToolGrammar grammar(tools);
        const std::string call = "<tool_call>\n<function=Bash>\n<parameter=command>echo '你好'; x < 3\n"
            "</parameter>\n</function>\n</tool_call>";
        int state = 0;
        for (char c : call) { state = grammar.Advance(state, std::string(1, c)); Check(state >= 0, "valid byte prefix"); }
        Check(grammar.CanEnd(state), "closed call can end");
        Check(grammar.Advance(0, call) == state, "token boundaries cannot change state");
        Check(grammar.Advance(0, "<think>example: <tool_call>function is invalid</think>" + call) >= 0,
              "reasoning text is outside tool grammar");
        Check(grammar.Advance(0, "thinking\n" + call + call) >= 0, "text and multiple calls");
        Check(grammar.Advance(0, "<tool_call><function=Ping></function></tool_call>") >= 0, "zero parameters");
        Check(grammar.Advance(0, "<tool_call> <function= Bash ></function> </tool_call>") >= 0, "optional gaps");
        for (const auto &bad : {
                "<tool_call>\nfunction_calls>", "<tool_call>\n<function=Unknown>",
                "<tool_call><function=Read><parameter=command>",
                "<tool_call><function=Bash><parameter=command>x</function>",
                "<tool_call><function=Bash><parameter=command>x<tool_call>",
                "<tool_call><function=Bash></function>junk", "<tool_call>\n\n"})
            Check(grammar.Advance(0, bad) < 0, "malformed call must be rejected");
        const std::string value = "<tool_call><function=Bash><parameter=command>";
        int inValue = grammar.Advance(0, value);
        Check(!grammar.CanEnd(inValue), "no EOS inside call");
        int longValue = grammar.Advance(inValue, std::string(20000, 'x'));
        Check(grammar.Advance(longValue, "</parameter></function></tool_call>") >= 0, "long argument retains grammar");
        int branch = grammar.Advance(inValue, "</parameter><parameter=description>");
        Check(branch >= 0 && grammar.Advance(inValue, "still command") >= 0, "private speculative branches");
        Check(grammar.Advance(inValue, "</parameX") >= 0, "non-marker raw argument text");

        auto vocab = std::make_shared<std::vector<std::string>>(std::initializer_list<std::string>{
            "<tool_call>", "\n", "function", "<", "function=Bash>",
            "</function></tool_call>", "<eos>", "<parameter=command>x</parameter>", "", "oops"});
        vocab->resize(128); // Padding in lm_head has no tokenizer entry.
        grammar.Bind(vocab, {6});
        int header = grammar.AdvanceToken(grammar.AdvanceToken(0, 0), 1);
        auto mask = grammar.Mask(header);
        auto allows = [&](int id) { return ((*mask)[id / 32] >> (id % 32)) & 1; };
        Check(!allows(2) && allows(3) && !allows(6), "actual failing header mask");
        int afterName = grammar.AdvanceToken(grammar.AdvanceToken(header, 3), 4);
        Check(afterName >= 0 && grammar.AdvanceToken(afterName, 7) >= 0, "multi-transition token");
        Check(grammar.AdvanceToken(afterName, 6) < 0, "EOS is not a raw value");
        int closed = grammar.AdvanceToken(afterName, 5);
        Check(closed >= 0 && grammar.AdvanceToken(closed, 6) >= 0, "EOS after full closure");
        Check(grammar.Mask(header) == mask, "immutable cached state mask");
        Check(mask->size() == 4 && mask->back() == 0, "padded output vocabulary stays masked");

        // Compilation includes states with no legal token for this tokenizer.
        // Looking at their raw bitset must never enable unconstrained sampling.
        for (bool compile : {false, true}) {
            MimoToolGrammar dead(tools);
            auto limited = std::make_shared<std::vector<std::string>>(1, "hello");
            dead.Bind(limited, {});
            int state = dead.Advance(0, "<tool_call>");
            if (compile) dead.Compile(state);
            Check(dead.Mask(state, false)->at(0) == 0, "expected an empty grammar mask");
            bool rejected = false;
            try { dead.Mask(state); } catch (const std::runtime_error &) { rejected = true; }
            Check(rejected, "impossible grammar state was accepted");
        }

        MimoToolGrammar required(tools, true, true);
        Check(!required.CanEnd(0), "required tool blocks early EOS");
        int done = required.Advance(0, call);
        Check(required.CanEnd(done), "required call completed");
        Check(required.Advance(done, "<tool_call>") < 0, "parallel=false blocks a second call");
        bool invalid = false;
        try { MimoToolGrammar bad(std::map<std::string, std::vector<std::string>>{{"bad>name", {}}}); } catch (const std::invalid_argument &) { invalid = true; }
        Check(invalid, "unrepresentable names fail explicitly");
        std::cout << "ALL_PASS MiMo tool grammar\n";
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
