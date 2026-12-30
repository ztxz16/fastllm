#pragma once
#include "device.cuh"
#include <cstring>

namespace fastllm::magi2::expert {
constexpr int input = 512, hidden = 2048;

struct Tile {
    int start, count, expert, segment;
};

// The two projections are rounded to BF16 before the activation, just as
// when passing the result of a separate GEMM to swiglu7.
__device__ inline float activate(B gate, B up) {
    float g = fminf(float(gate), 7.f), v = fminf(7.f, fmaxf(-7.f, float(up)));
    return g * sigmoid(1.702f * g) * (v + 1);
}

// Each shared row holds 32 BF16 values. XOR the 16-byte vector index
// with the low row bits so that ldmatrix can read eight rows in parallel.
__device__ inline unsigned offset(int row, int vec) {
    return (row * 4 + ((row % 4) ^ vec)) * 16;
}

// Map a 16-element W1 scale group to its two 16-byte stores. Each panel
// has 64 gate and 64 up rows. Store each K slice in its final shared layout
// so the GEMM can issue linear copies without a separate weight transpose.
__device__ inline unsigned gateVector(unsigned group, unsigned halfIndex) {
    constexpr unsigned groups = input / 16;
    unsigned row = group / groups, col = group % groups;
    unsigned panel = row / (2 * hidden) * (hidden / 64) + row % hidden / 64;
    unsigned r = row % 64 + (row / hidden % 2) * 64;
    unsigned slice = panel * (input / 32) + col / 2;
    return slice * (128 * 4) + offset(r, col % 2 * 2 + halfIndex) / 16;
}
__device__ inline void copy(unsigned dst, const B *src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
__device__ inline void matrix(unsigned *r, unsigned p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(p));
}
__device__ inline void mma(float *c, const unsigned *a, const unsigned *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Each CTA computes 128 columns, paired as 64 gate/up values for W1.
// A split W2 tile uses half as many rows to fit both the current partial
// and its running FP32 sum in registers. Experts need no row padding.
enum class Projection { GateUp, Down, SplitDown };
template <Projection kind>
__global__ __launch_bounds__(128) void project(const B *x, const B *w, B *y, const Tile *tiles) {
    constexpr bool up = kind == Projection::GateUp, split = kind == Projection::SplitDown;
    constexpr int rows = split ? 64 : 128, fragments = rows / 32;
    constexpr int depth = up ? input : hidden, width = up ? hidden : input;
    constexpr int stages = 3, bytes = (rows + 128) * 64, steps = depth / 32;
    __shared__ __align__(16) unsigned char mem[stages * bytes];
    unsigned base = __cvta_generic_to_shared(mem);
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    Tile t = tiles[blockIdx.y];
    int colBase = blockIdx.x * (up ? 64 : 128);
    x += size_t(t.start) * depth;
    w += (size_t(t.expert) * (up ? 2 * hidden : input) + blockIdx.x * 128) * depth;
    y += size_t(t.start) * width + colBase;
    auto load = [&](int k) {
        int row = tid / 4, vec = tid % 4;
        unsigned stage = base + (k % stages) * bytes;
        unsigned dst = stage + offset(row, vec);
        int s = k * 32 + vec * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = row + i * 32;
            if (i * 32 < rows)
                copy(dst + i * 2048, x + (r < t.count ? r * depth : 0) + s, r < t.count);
            if constexpr (up) {
                int vecIndex = i * 128 + tid;
                copy(stage + rows * 64 + vecIndex * 16, w + k * (128 * 32) + vecIndex * 8, true);
            } else
                copy(dst + rows * 64 + i * 2048, w + r * depth + s, true);
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[fragments][4][2][4] = {}, sum[fragments][4][2][4] = {};
    int left = t.segment;
    load(0);
    load(1);
    asm volatile("cp.async.wait_group 1;");
    __syncthreads();
    // Unroll W1's 16 slices so the three stage addresses are constants.
    // W2 has a longer K loop, where full unrolling increases code size.
    constexpr int unrollCount = up ? steps : 4;
#pragma unroll unrollCount
    for (int k = 0; k < steps; ++k) {
        // Keep two transfers ahead, committing empty groups while draining.
        if (k + 2 < steps)
            load(k + 2);
        else
            asm volatile("cp.async.commit_group;");
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            unsigned stage = base + (k % stages) * bytes;
            unsigned pa = stage + offset(lane % 16, lane / 16 + sub * 2);
            unsigned pb = stage + rows * 64 + offset(lane % 8 + lane / 16 * 8, lane / 8 % 2 + sub * 2);
            unsigned a[fragments][4], b[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < fragments)
                    matrix(a[i], pa + (warp / 2 * (rows / 2) + i * 16) * 64);
                int col = up ? warp % 2 * 32 + i / 2 * 64 + i % 2 * 16 : warp % 2 * 64 + i * 16;
                matrix(b[i], pb + col * 64);
            }
#pragma unroll
            for (int i = 0; i < fragments; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int f = 0; f < 2; ++f)
                        mma(acc[i][j][f], a[i], b[j] + f * 2);
        }
        if constexpr (split) {
            left -= 32;
            if (!left || k == steps - 1) {
#pragma unroll
                for (int i = 0; i < fragments; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
#pragma unroll
                        for (int f = 0; f < 2; ++f)
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                sum[i][j][f][u] += acc[i][j][f][u];
                                acc[i][j][f][u] = 0;
                            }
                left = t.segment;
            }
        }
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < fragments; ++i)
#pragma unroll
        for (int j = 0; j < (up ? 2 : 4); ++j)
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    int r = warp / 2 * (rows / 2) + i * 16 + lane / 4 + s * 8;
                    int c = warp % 2 * (up ? 32 : 64) + j * 16 + f * 8 + lane % 4 * 2;
                    float out[2];
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        int z = s * 2 + u;
                        if constexpr (up)
                            out[u] = activate(B(acc[i][j][f][z]), B(acc[i][j + 2][f][z]));
                        else
                            out[u] = split ? sum[i][j][f][z] : acc[i][j][f][z];
                    }
                    if (r < t.count)
                        *reinterpret_cast<__nv_bfloat162 *>(y + r * width + c) =
                            __floats2bfloat162_rn(out[0], out[1]);
                }
}

// cuBLAS may split the 2048-element dot product differently for each row
// count. Probe its reduction order once on the executing GPU. Opposite
// products in the reversed second half make rounding differences visible
// even after the output is narrowed to BF16.
constexpr int probeRows = 4096;
static __global__ void probeData(B *x, B *w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int col = i % hidden, row = i / hidden;
    bool second = col >= hidden / 2;
    unsigned k = second ? hidden - 1 - col : col;
    unsigned z = k * 8263923u + 1736482u;
    z = ((z >> 12) ^ z) * 125389857u;
    x[i] = B((float(z % 2047) - 1023) / 191.f);
    if (row < input) {
        z += row * 92827371u;
        z = ((z >> 13) ^ z) * 39993601u;
        w[i] = B((float(z % 2047) - 1023) / (second ? -273.f : 273.f));
    }
}

// Some GEMM schedules can partition K differently across output tiles.
// Identical input rows must all reproduce the same reduction signature.
static __global__ void checkRows(const B *y, int n, int *mismatch) {
    auto pairs = reinterpret_cast<const unsigned *>(y);
    unsigned first = pairs[threadIdx.x];
    bool different = false;
    for (int i = blockIdx.x + 1; i < n; i += gridDim.x)
        different |= pairs[i * (input / 2) + threadIdx.x] != first;
    if (__syncthreads_or(different) && !threadIdx.x)
        atomicExch(mismatch, 1);
}

using Segments = std::array<int, probeRows + 1>;
inline Segments calibrate() {
    constexpr int candidates = hidden / 32;
    Buf<B> x(probeRows * hidden), w(input * hidden), samples(candidates * input), ref(2 * probeRows * input);
    Buf<int> mismatch(probeRows + 1);
    mismatch.clear();
    probeData<<<grid(x.n), 256>>>(x.p, w.p);
    vector<Tile> tiles;
    for (int i = 0; i < candidates; ++i)
        tiles.push_back({i, 1, 0, (i + 1) * 32});
    Buf<Tile> schedule(tiles);
    project<Projection::SplitDown><<<dim3(input / 128, candidates), 128>>>(x.p, w.p, samples.p, schedule.p);
    // Retain just the first row of each output by overlapping the rest.
    // All real and probe operands start at a multiple of 1024 bytes.
    for (int n = 2; n <= probeRows; ++n) {
        B *y = ref.p + (n - 1) * input;
        mm(x.p, w.p, y, n, hidden, input);
        checkRows<<<(n + 7) / 8, input / 2>>>(y, n, mismatch.p + n);
    }
    auto mixed = mismatch.host();
    auto expected = ref.host(), actual = samples.host();
    Segments result{};
    for (int n = 2; n <= probeRows; ++n) {
        if (mixed[n])
            continue;
        for (int i = 0; i < candidates; ++i) {
            if (std::memcmp(expected.data() + (n - 1) * input, actual.data() + i * input, input * sizeof(B)))
                continue;
            if (result[n]) {
                result[n] = 0;
                break;
            }
            result[n] = tiles[i].segment;
        }
    }
    return result;
}

inline const Segments &segments() {
    static thread_local int device = -1;
    static thread_local Segments table{};
    int id;
    GPU(cudaGetDevice(&id));
    if (device != id) {
        table = calibrate();
        device = id;
    }
    return table;
}

// Upload both projections' schedules together before running W1. Single
// rows, large experts and unrecognized reductions stay on the original GEMM.
struct Plan {
    Buf<Tile> schedule;
    vector<Tile> fallback;
    int upTiles, downTiles, splitTiles;

    explicit Plan(const vector<int> &offsets) {
        const auto &table = segments();
        vector<Tile> tiles, regular, split;
        tiles.reserve(offsets.back() / 64 + offsets.size() * 2);
        for (int e = 0; e + 1 < int(offsets.size()); ++e) {
            int start = offsets[e], n = offsets[e + 1] - start;
            if (!n)
                continue;
            int k = n <= probeRows ? table[n] : 0;
            for (int i = 0; i < n; i += 128) {
                Tile tile{start + i, std::min(128, n - i), e, k};
                tiles.push_back(tile);
                if (k == hidden)
                    regular.push_back(tile);
            }
            if (!k)
                fallback.push_back({start, n, e, 0});
            else if (k < hidden)
                for (int i = 0; i < n; i += 64)
                    split.push_back({start + i, std::min(64, n - i), e, k});
        }
        upTiles = int(tiles.size());
        downTiles = int(regular.size());
        splitTiles = int(split.size());
        tiles.insert(tiles.end(), regular.begin(), regular.end());
        tiles.insert(tiles.end(), split.begin(), split.end());
        schedule = Buf<Tile>(tiles);
    }
    void gateUp(const B *x, const B *w, B *y) const {
        project<Projection::GateUp><<<dim3(hidden / 64, upTiles), 128>>>(x, w, y, schedule.p);
        GPU(cudaGetLastError());
    }
    void down(const B *x, const B *w, B *y) const {
        const Tile *p = schedule.p + upTiles;
        if (downTiles)
            project<Projection::Down><<<dim3(input / 128, downTiles), 128>>>(x, w, y, p);
        if (splitTiles)
            project<Projection::SplitDown><<<dim3(input / 128, splitTiles), 128>>>(x, w, y, p + downTiles);
        GPU(cudaGetLastError());
        for (const Tile &t : fallback)
            mm(x + size_t(t.start) * hidden, w + size_t(t.expert) * input * hidden, y + size_t(t.start) * input,
               t.count, hidden, input);
    }
};
} // namespace fastllm::magi2::expert
