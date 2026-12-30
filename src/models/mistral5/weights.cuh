#pragma once

#include "device.cuh"
#include "storage.cuh"
#include "loader.h"
#include <string>
#include <vector>

namespace fastllm::mistral5 {

// Allocate each tensor at its final address before scheduling reads.
class Checkpoint {
    Storage &gpu;
    Reader reader;
    int readers;
    bool deferMapping;
    BF *embedding = nullptr;
    cuda::MappedHostBuffer *mappedEmbedding = nullptr;
    struct ColdLayer {
        Layer *layer;
        cuda::MappedHostBuffer *records;
        std::string prefix;
        std::vector<int> order;
    };
    std::vector<ColdLayer> pending;
    struct Conversion {
        std::string scale;
        BF *out;
        size_t offset;
        int rows, cols, part;
        int elements() const { return rows * cols / (part < 0 ? 1 : 2); }
    };
    std::vector<Conversion> conversions;
    size_t scaleCount[2]{};
    Storage *densePeer = nullptr;
    int primary = 0, peer = -1;
    BF *coldBase = nullptr;
    int coldLayer = 0;

    void copy(const std::string &name, void *out, const char *dtype, int rows, int cols = 0, int part = -1);
    void matrix(const std::string &name, BF *out, int rows, int cols, bool mx, int part = -1);
    Connection connection(const std::string &prefix, const std::string &branch);
    void expertProjections(Layer &l, const std::string &p, bool draft);
    void pinWeights();
    void convertWeights();
    void compactRank(std::vector<Layer> &layers, Storage &owner, bool remote, bool projects);

public:
    Checkpoint(Storage &gpu, const std::string &dir, int other, int threads, bool defer);
    void split(Storage &storage) { densePeer = &storage; }
    BF *bf(const std::string &name, int rows, int cols = 0);
    BF *draftProjection();
    Connection boundary(int layer);
    void loadEmbedding(bool mapped);
    VocabHead vocabShard(Storage &owner, int rank);
    Layer load(int i, int capacity, int hot, int sparseLayers, int indexBatch = 1);
    void experts(Layer &l, int layer, bool hybrid, const int *order = nullptr, Expert *host = nullptr);
    void compact(std::vector<Layer> &layers, int workspace);
    void compactVocab(Storage &owner, VocabHead &head, int rows);
    void compactDense(std::vector<Layer> &layers);
    void prepareDecode(std::vector<Layer> &layers, BF *&projectScratch, bool compactFFN);
    static void prepareConnections(Connection &first, std::vector<Layer> &layers, Connection &last);
    void flush() { reader.flush(readers); }
    BF *finish();
};

} // namespace fastllm::mistral5
