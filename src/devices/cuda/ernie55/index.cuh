// The TP ranks own disjoint query rows. Exchange the selected history as a
// bit set and reconstruct ascending token IDs and the causal window locally.
namespace {
__global__ void PackHistoryMask(const int *top, unsigned *mask, int words) {
    extern __shared__ unsigned bits[];
    for (int j = threadIdx.x; j < words; j += blockDim.x) bits[j] = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < 2048; j += blockDim.x) {
        const int id = top[size_t(blockIdx.x) * 2048 + j];
        if (id >= 0) atomicOr(bits + (id >> 5), 1u << (id & 31));
    }
    __syncthreads();
    for (int j = threadIdx.x; j < words; j += blockDim.x)
        mask[size_t(blockIdx.x) * words + j] = bits[j];
}

__global__ void ExpandHistoryMask(const unsigned *mask, int *ids, int words, int position) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage temp;
    const int row = blockIdx.x;
    int *out = ids + size_t(row) * 2176;
    int used = 0;
    for (int first = 0; first < words; first += 256) {
        const int j = first + threadIdx.x;
        unsigned bits = j < words ? mask[size_t(row) * words + j] : 0;
        int prefix, total;
        Scan(temp).ExclusiveSum(__popc(bits), prefix, total);
        for (int k = used + prefix; bits; ++k) {
            out[k] = j * 32 + __ffs(bits) - 1;
            bits &= bits - 1;
        }
        used += total;
        __syncthreads();
    }
    for (int k = used + threadIdx.x; k < 2048; k += 256) out[k] = -1;
    if (threadIdx.x < 128) out[2048 + threadIdx.x] = position + row - 127 + threadIdx.x;
}
}
void PackDsaMask(const Data &top, Data &mask, int first) {
    const int words = mask.dims.back();
    PackHistoryMask<<<top.dims[1], 256, words * sizeof(unsigned), cudaStreamPerThread>>>(
        static_cast<const int *>(top.cudaData), static_cast<unsigned *>(mask.cudaData) + size_t(first) * words, words);
}
void ExpandDsaMask(const Data &mask, Data &ids, int position) {
    ExpandHistoryMask<<<ids.dims[0], 256, 0, cudaStreamPerThread>>>(static_cast<const unsigned *>(mask.cudaData),
        static_cast<int *>(ids.cudaData), mask.dims.back(), position);
}
