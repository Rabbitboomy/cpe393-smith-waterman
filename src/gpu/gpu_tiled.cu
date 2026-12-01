// Stage two: one block per 256 x 256 tile of a long pair. A kernel launch for
// each tile anti-diagonal supplies the global dependency barrier. The cells
// inside a tile use the same three-diagonal shared-memory wavefront as v1.
//
// Only the previous/current tile frontiers are retained: bottom and right edges
// including their corners. With the shorter sequence along columns this costs
// 4 * (TILE + 1) * ceil(min(n,m) / TILE) ints, about 16 MB at a million bases.
// No n*m matrix or all-tiles boundary store is allocated. Pairs run sequentially
// so a batch also reuses this bounded workspace.
#include "sw_gpu.h"
#include "sw_tile.h"

namespace {

constexpr int kThreads = 128;
constexpr unsigned kFull = 0xffffffffu;
int* g_frontiers = nullptr;
size_t g_frontier_ints = 0;

__global__ void sw_kernel_tiled(const uint8_t* a, const uint8_t* b, int n, int m,
                                int wave, int first_col, const int* prev_bottom,
                                const int* prev_right, int* next_bottom,
                                int* next_right, int* score) {
    using namespace sw::tiled;
    __shared__ int diagonal[3 * STRIDE];
    __shared__ int warp_max[kThreads / 32];
    const int col = first_col + int(blockIdx.x);
    const int row = wave - col;
    const int row0 = row * TILE, col0 = col * TILE;
    const int height = min(TILE, n - row0), width = min(TILE, m - col0);
    const int* top = row ? prev_bottom + size_t(col) * STRIDE : nullptr;
    const int* left = col ? prev_right + size_t(col - 1) * STRIDE : nullptr;
    int* bottom = next_bottom + size_t(col) * STRIDE;
    int* right = next_right + size_t(col) * STRIDE;
    if (threadIdx.x == 0) {
        bottom[0] = left ? left[height] : 0;
        right[0] = top ? top[width] : 0;
    }
    int* prev2 = diagonal;
    int* prev1 = diagonal + STRIDE;
    int* cur = diagonal + 2 * STRIDE;
    int best = 0;
    for (int k = 2; k <= height + width; ++k) {
        const int lo = max(1, k - width), hi = min(height, k - 1);
        for (int i = lo + int(threadIdx.x); i <= hi; i += kThreads) {
            const int j = k - i;
            const int sub = a[row0 + i - 1] == b[col0 + j - 1] ? sw::MATCH : sw::MISMATCH;
            const int h = cell(prev2, prev1, top, left, i, j, sub);
            cur[i] = h;
            best = max(best, h);
            if (i == height) bottom[j] = h;
            if (j == width) right[i] = h;
        }
        __syncthreads();
        int* old = prev2;
        prev2 = prev1; prev1 = cur; cur = old;
    }
    // One atomic per tile rather than one per thread.
    for (int offset = 16; offset; offset >>= 1)
        best = max(best, __shfl_down_sync(kFull, best, offset));
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < kThreads / 32; ++w) best = max(best, warp_max[w]);
        atomicMax(score, best);
    }
}

}  // namespace

GpuResult sw_gpu_tiled(const sw::PackedBatch& hb, int* scores_host) {
    using namespace sw::tiled;
    int max_cols = 0;
    for (size_t p = 0; p < hb.n(); ++p) {
        const int shorter = std::min(hb.a_len[p], hb.b_len[p]);
        max_cols = std::max(max_cols, (shorter - 1) / TILE + 1);
    }
    const size_t edge_ints = size_t(max_cols) * STRIDE;
    const size_t need = 4 * edge_ints;
    if (need > g_frontier_ints) {
        if (g_frontiers) CUDA_CHECK(cudaFree(g_frontiers));
        CUDA_CHECK(cudaMalloc(&g_frontiers, need * sizeof(int)));
        g_frontier_ints = need;
    }
    return run_simple(hb, scores_host, [&](const DeviceBatch& d) {
        CUDA_CHECK(cudaMemsetAsync(d.scores, 0, sizeof(int) * d.n));
        for (int p = 0; p < d.n; ++p) {
            int n = hb.a_len[p], m = hb.b_len[p];
            const uint8_t* a = d.a + hb.a_off[p];
            const uint8_t* b = d.b + hb.b_off[p];
            if (m > n) { std::swap(n, m); std::swap(a, b); }
            const int tile_rows = (n - 1) / TILE + 1, tile_cols = (m - 1) / TILE + 1;
            int* prev_bottom = g_frontiers;
            int* prev_right = g_frontiers + edge_ints;
            int* next_bottom = g_frontiers + 2 * edge_ints;
            int* next_right = g_frontiers + 3 * edge_ints;
            for (int k = 0; k < tile_rows + tile_cols - 1; ++k) {
                const Wave w = wave_columns(k, tile_rows, tile_cols);
                sw_kernel_tiled<<<w.count, kThreads>>>(a, b, n, m, k, w.first_col,
                    prev_bottom, prev_right, next_bottom, next_right, d.scores + p);
                CUDA_CHECK(cudaGetLastError());
                std::swap(prev_bottom, next_bottom);
                std::swap(prev_right, next_right);
            }
        }
    });
}
