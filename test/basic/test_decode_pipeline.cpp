#include "models/basellm.h"
#include <functional>
#include <iostream>
#include <stdexcept>
using namespace fastllm;
static void Check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
struct Model : basellm {
    int submits = 0, collects = 0, outstanding = 0, failAt = -1, eosAt = -1, cancelAt = -1;
    int invalidResultAt = -1;
    bool supported = true, historySupported = false, rowFence = false, consumedTerminal = false;
    bool consumeEarly = true, retired = false;
    std::function<void()> onDecline;
    std::vector<ResponseContext *> fenced;
    long long generated = 0;
    std::vector<std::string> events;
    Model(int rows, int limit) {
        saveHistoryChat = false; max_positions = 100; eos_token_id = 99;
        for (int row = 0; row < rows; ++row) {
            auto *c = new ResponseContext();
            c->Init(0, FLOAT32, FLOAT32); c->curTokens = 1; c->preTokens = 4;
            c->intParams["index"] = 0; c->intParams["promptLen"] = 4;
            c->currentTokens = {7}; c->allTokens = {1,2,3,4,7};
            c->generationConfig.repeat_penalty = 1;
            c->generationConfig.output_token_limit = limit;
            responseContextDict.dicts[row] = c;
        }
    }
    std::string MakeInput(const std::string &, int, const std::string &) override { return {}; }
    std::string MakeHistory(const std::string &, int, const std::string &, const std::string &) override { return {}; }
    void TryRecordResponseContext(ResponseContext *c) override {
        Check(outstanding == 0 || std::find(fenced.begin(), fenced.end(), c) != fenced.end(), "terminal request published before pipeline drained");
    }
    void OnResponseContextFinished(ResponseContext *c) override {
        Check(c->isEnding && outstanding == 0, "slow consumer KV retired before safe boundary");
        retired = true;
    }
    struct Pipe : DecodePipeline {
        Model &m; std::vector<ResponseContext *> contexts; int tickets[2]{-1,-1};
        Pipe(Model &m, const std::vector<ResponseContext *> &c) : m(m), contexts(c) {}
        bool Submit(int slot, int input = -1) override {
            if (m.submits == m.failAt) {
                if (m.onDecline) m.onDecline();
                return false;
            }
            Check(tickets[slot] < 0, "result slot overwritten");
            if (input >= 0) Check(tickets[input] >= 0, "GPU token released too early");
            tickets[slot] = ++m.submits; ++m.outstanding;
            m.events.push_back("submit"); return true;
        }
        std::vector<int> Collect(int slot) override {
            Check(tickets[slot] > 0, "invalid result slot");
            const int step = tickets[slot]; tickets[slot] = -1; --m.outstanding; ++m.collects;
            if (m.rowFence && m.consumeEarly && !m.fenced.empty() && !m.consumedTerminal) {
                int token;
                Check(m.FetchResponseTokensBatch(0, &token, 1) == -1, "retired row still waits for peer sampling");
                m.consumedTerminal = true;
            }
            if (step == m.cancelAt) contexts[0]->isAbort = true;
            std::vector<int> result(contexts.size(), 10 + step);
            if (step == m.eosAt) result[0] = 99;
            if (step == m.invalidResultAt) result.clear();
            m.events.push_back("collect"); return result;
        }
        bool WaitForRetiringRows(const std::vector<int> &rows) override {
            if (!m.rowFence) return false;
            for (int row : rows) m.fenced.push_back(contexts.at(row));
            return true;
        }
        void Drain() override {
            for (int &ticket : tickets) if (ticket >= 0) { ticket = -1; --m.outstanding; }
        }
    };
    bool SupportsDecodePipeline() const override { return supported; }
    bool SupportsDecodePipelineHistory() const override { return historySupported; }
    std::unique_ptr<DecodePipeline> CreateDecodePipeline(const std::vector<ResponseContext *> &c) override {
        if (!supported) return nullptr;
        return std::unique_ptr<DecodePipeline>(new Pipe(*this,c));
    }
    bool Run() {
        std::unique_lock<std::mutex> lock(dictLocker);
        const bool ran = RunDecodePipeline(lock, 64, 100, &generated);
        size_t published = 0;
        for (auto &entry : responseContextDict.dicts) published += entry.second->resultTokenQueue.size();
        Check(generated == (long long)published, "decode speed counter includes missing/discarded tokens");
        return ran;
    }
    uint64_t OutputVersion() {
        uint64_t version = 0;
        Check(FetchResponses(nullptr, nullptr, 0, 1, nullptr, 0, nullptr, 0, 0, version) == 0,
              "output notification probe failed");
        return version;
    }
};

static void TestPlanMembershipOnFallback() {
    for (bool replace : {false, true}) {
        Model m(1, 3);
        auto &requests = m.responseContextDict;
        const int terminal = requests.CreateHandle();
        requests.GetHandle(terminal)->isEnding = true;
        const auto planned = requests.MembershipStamp();
        m.failAt = 0;
        Check(!m.Run() && planned == requests.MembershipStamp(), "unchanged fallback invalidated plan");
        m.onDecline = [&] {
            int token;
            Check(m.FetchResponseTokensBatch(terminal, &token, 1) == -1, "terminal output was not drained");
            if (replace) {
                std::lock_guard<std::mutex> guard(m.dictLocker);
                requests.nextHandle = terminal;
                Check(requests.CreateHandle() == terminal, "expected replacement handle");
            }
        };
        Check(!m.Run() && planned != requests.MembershipStamp(), "fallback reused obsolete request membership");
        Check(requests.dicts.size() == (replace ? 2u : 1u), "unexpected live request count");
        Check(m.generated == 0, "declined submit published output");
    }
}

static void TestVerifiedAdmissionYield() {
    struct Verified : Model {
        Verified() : Model(2, 8) {}
        int VerifiedDecodeWidth() const override { return 8; }
        bool RunVerifiedDecode(const std::vector<ResponseContext *> &, std::unique_lock<std::mutex> &,
                int, long long, long long *, std::chrono::system_clock::time_point *) override {
            ++submits;
            return true;
        }
    } m;
    std::unique_lock<std::mutex> lock(m.dictLocker);
    m.pollPDBeforeVerifiedDecode = true;
    // The first scan could not run a verified target even without the yield.
    auto *arrival = m.responseContextDict.dicts.at(0);
    arrival->currentTokens.clear();
    Check(!m.RunDecodePipeline(lock, 64, 100), "verified chain skipped PD admission");
    arrival->currentTokens = {7};
    std::set<int> waiting;
    Check(m.RunDecodePipeline(lock, 64, 100, nullptr, nullptr, nullptr, &waiting) && m.submits == 1,
          "first post-admission verification was forced through eager forward");
    m.pollPDBeforeVerifiedDecode = true;
    Check(m.RunDecodePipeline(lock, 64, 100, nullptr, nullptr, nullptr, &waiting) && m.submits == 2,
          "an already-polled admission was forced to yield twice");
}

static void TestKVAdmissionReserve() {
    struct ReplayModel : Model {
        mutable PagedCacheManager pool;
        ReplayModel() : Model(2, 8) {
            max_positions = 12;
            pool.pageLen = 2;
            pool.SetMaxPages(6);
            SetPrefillBatching(8, 0);
        }
        bool SupportsPrefillBatching() const override { return true; }
        bool SupportsSharedPagedKVPool() const override { return true; }
        bool SupportsKVReplay() const override { return true; }
        PagedCacheManager *GetPagedKVCacheBudgetManager(const ResponseContext *) const override { return &pool; }
    };
    for (bool chunked : {false, true}) for (int reserve : {-1, 0, 32, 4096}) {
        ReplayModel model;
        model.prefillScheduling.chunked = chunked;
        if (reserve >= 0) Check(model.SetKVAdmissionReserve(reserve), "KV admission override failed");
        const int expectedWindow = !chunked ? 0 : (reserve < 0 ? 4096 : reserve);
        Check(model.GetKVAdmissionWindow() == expectedWindow, "unexpected KV admission window");
        Check(model.Run(), "KV admission pipeline did not start");
        // Six free pages across two requests allow four steps after the partial-page allowance.
        Check(model.submits == (expectedWindow > 0 ? 4 : 7) && model.collects == model.submits,
              "KV admission and decode pipeline disagree on the reservation policy");
    }
}

int main() {
    TestVerifiedAdmissionYield();
    TestKVAdmissionReserve();
    TestPlanMembershipOnFallback();
    for (bool history : {false, true}) for (int batch : {1,2,3,5,8,17}) for (int limit : {2,3,7}) {
        Model m(batch,limit); m.saveHistoryChat = history; m.historySupported = true;
        Check(m.Run(), "pipeline not selected");
        Check(m.OutputVersion() > 0, "pipeline tokens did not wake batched response readers");
        Check(m.submits == limit-1 && m.collects == m.submits, "wrong forward count");
        for (auto &entry : m.responseContextDict.dicts) {
            auto *c=entry.second;
            Check(c->curTokens==limit && c->resultTokenQueue.size()==size_t(limit-1), "missing/extra output");
            Check(c->intParams["index"]==limit-1 && c->preTokens==limit+3, "wrong scheduler position");
        }
        if(limit>2) Check(m.events[0]=="submit" && m.events[1]=="submit" && m.events[2]=="collect", "host wait before next submit");
    }
    for (bool history : {false, true}) for (int stop : {1,2,3}) {
        Model m(3,8); m.saveHistoryChat = history; m.historySupported = true;
        m.eosAt=stop; Check(m.Run(), "EOS pipeline");
        Check(m.outstanding==0, "EOS did not drain");
        Check(m.responseContextDict.dicts[0]->isEnding, "EOS ignored");
        Check(m.responseContextDict.dicts[0]->resultTokenQueue.size()==size_t(stop-1), "post-EOS token exposed");
        Check(m.responseContextDict.dicts[1]->curTokens==stop+2, "survivor lookahead lost");
    }
    {
        Model m(3,8); m.historySupported=true; m.saveHistoryChat=true; m.rowFence=true;
        m.eosAt=1;
        Check(m.Run() && m.consumedTerminal && m.responseContextDict.dicts.count(0)==0,
              "consumer could not free the fenced request during lookahead");
        for (auto &entry : m.responseContextDict.dicts)
            Check(entry.second->curTokens==8 && entry.second->resultTokenQueue.size()==7,
                  "survivors lost or duplicated a token after compaction");
        Check(m.outstanding==0, "survivor tickets leaked");
    }
    {
        Model m(3,8); m.rowFence = true; m.consumeEarly = false; m.eosAt = 1;
        Check(m.Run() && m.retired && m.responseContextDict.dicts.at(0)->isEnding &&
              m.responseContextDict.dicts.at(1)->curTokens == 8, "slow consumer delayed KV retirement");
    }
    { Model m(3,8); m.cancelAt=1; Check(m.Run(),"cancel"); Check(m.responseContextDict.dicts[0]->resultTokenQueue.empty(),"post-cancel output"); }
    { Model m(2,8); m.failAt=0; Check(!m.Run() && m.submits==0,"initial admission mutated state"); }
    { Model m(2,8); m.failAt=1; Check(m.Run() && m.collects==1,"mid-chain admission lost current token"); }
    {
        Model m(2,8); m.invalidResultAt=1;
        Check(m.Run() && m.outstanding==0,"malformed result did not drain lookahead");
        Check(m.OutputVersion() > 0, "pipeline error did not wake batched response readers");
        for (auto &entry : m.responseContextDict.dicts)
            Check(entry.second->isEnding && entry.second->error==ResponseContextErrorRuntime &&
                  entry.second->resultTokenQueue.empty(),"malformed result published output or lost error");
    }
    { Model m(2,8); m.supported=false; Check(!m.Run(),"unsupported adapter fallback"); }
    { Model m(2,8); m.saveHistoryChat=true; Check(!m.Run(),"history fallback"); }
    { Model m(2,8); m.responseContextDict.dicts[0]->generationConfig.repeat_penalty=1.2f; Check(!m.Run(),"history-dependent sampling fallback"); }
    std::cout << "DECODE PIPELINE PASS\n";
}
