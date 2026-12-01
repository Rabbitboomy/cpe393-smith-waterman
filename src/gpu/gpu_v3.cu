// gpu_v3.cu — owner: Titiwut (originally assigned to Puwanut; reassigned Nov 30).
// WARP SHUFFLE. Different thread mapping from v0-v2:
//
//   - one WARP per pair (4 warps = 4 pairs per block); no __syncthreads at all
//   - the matrix is processed in horizontal strips of 32 * R rows (R = 4);
//     lane t owns R consecutive rows of the strip and walks along the columns
//   - lane t works one step behind lane t-1, so at step s it computes column
//     j = s - t + 1 for its R rows: an anti-diagonal wavefront inside the warp
//   - the value lane t needs from the row above its first row, H(i-1, j), was
//     computed by lane t-1 (its last row) in the previous step: it is passed
//     register-to-register with __shfl_up_sync, and kept one more step it is
//     H(i-1, j-1). Inside a lane the R rows hand values down in registers.
//   - lane 0 takes the row above the strip from a per-pair row buffer that lane
//     31 of the previous strip wrote; it is prefetched one step ahead.
//
// Design decisions backed by earlier measurements:
//   - score by comparison (a == b), NOT the constant-memory table: v2 showed the
//     table is ~2x slower because a warp's lookups hit different addresses.
//   - R = 4 rows per lane: one shuffle, one b[j] load and one __syncwarp now
//     serve 4 cells instead of 1, and the 4 cells give the scheduler more work.
//   - row buffer in global memory (L1/L2-cached, read sequentially, prefetched)
//     rather than shared memory, so long sequences do not cap occupancy.
#include "sw_gpu.h"

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreads = 32 * kWarpsPerBlock;
constexpr int R = 4;  // rows per lane
constexpr int kStrip = 32 * R;
constexpr unsigned kFull = 0xffffffffu;

__global__ void sw_kernel_v3(DeviceBatch d, int* row_scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int pair = blockIdx.x * kWarpsPerBlock + warp;
    if (pair >= d.n) return;  // the whole warp leaves together, shuffles stay safe

    const int n = d.a_len[pair];
    const int m = d.b_len[pair];
    const uint8_t* a = d.a + d.a_off[pair];
    const uint8_t* b = d.b + d.b_off[pair];
    int* row_buf = row_scratch + size_t(pair) * (d.max_b + 1);  // indexed by column j

    int best = 0;
    for (int r0 = 0; r0 < n; r0 += kStrip) {
        const int i0 = r0 + lane * R + 1;                       // first row of this lane
        const int rows_valid = max(0, min(R, n - (i0 - 1)));    // rows of this lane that exist
        uint8_t ca[R];
#pragma unroll
        for (int r = 0; r < R; ++r) ca[r] = (r < rows_valid) ? a[i0 - 1 + r] : uint8_t(255);

        int h_left[R];  // H(row, j-1) for each of my rows
#pragma unroll
        for (int r = 0; r < R; ++r) h_left[r] = 0;
        int up_prev = 0;  // H(i0-1, j-1)
        int last = 0;     // H(my last row, j) from the previous step, sent down by shuffle
        int above_next = (lane == 0 && r0 > 0) ? row_buf[1] : 0;  // lane 0 prefetch

        for (int s = 0; s < m + 31; ++s) {
            const int j = s - lane + 1;
            int from_above = __shfl_up_sync(kFull, last, 1);  // lane t-1: H(i0-1, j)
            if (lane == 0) {
                from_above = (j <= m) ? above_next : 0;
                above_next = (r0 > 0 && j + 1 <= m) ? row_buf[j + 1] : 0;  // for the next step
            }
            if (rows_valid > 0 && j >= 1 && j <= m) {
                const uint8_t cb = b[j - 1];
                int diag = up_prev, up = from_above, h = 0;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int left = h_left[r];
                    h = max(0, diag + (ca[r] == cb ? sw::MATCH : sw::MISMATCH));
                    h = max(h, up + sw::GAP);
                    h = max(h, left + sw::GAP);
                    h_left[r] = h;
                    if (r < rows_valid) best = max(best, h);
                    diag = left;  // H(this row, j-1) is the next row's diagonal
                    up = h;       // H(this row, j)   is the next row's up
                }
                last = h;
                if (lane == 31) row_buf[j] = h;  // bottom row of the strip, for the next strip
            }
            up_prev = from_above;
            __syncwarp();  // orders lane 31's row_buf writes before lane 0's later reads
        }
        __syncwarp();
    }

    for (int off = 16; off > 0; off >>= 1) best = max(best, __shfl_down_sync(kFull, best, off));
    if (lane == 0) d.scores[pair] = best;
}

int* g_scratch = nullptr;
size_t g_scratch_ints = 0;

}  // namespace

int* v3_row_scratch(const DeviceBatch& whole) {
    const size_t need = size_t(whole.n) * size_t(whole.max_b + 1);
    if (need > g_scratch_ints) {  // allocated in the untimed warm-up run
        if (g_scratch) CUDA_CHECK(cudaFree(g_scratch));
        CUDA_CHECK(cudaMalloc(&g_scratch, need * sizeof(int)));
        g_scratch_ints = need;
    }
    return g_scratch;
}

void launch_v3(const DeviceBatch& d, int* row_scratch, cudaStream_t stream) {
    const int blocks = (d.n + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sw_kernel_v3<<<blocks, kThreads, 0, stream>>>(d, row_scratch);
}

GpuResult sw_gpu_v3(const sw::PackedBatch& hb, int* scores_host) {
    return run_simple(hb, scores_host, [](const DeviceBatch& d) { launch_v3(d, v3_row_scratch(d), 0); });
}
