// gpu_v2.cu — owner: Titiwut.
// v1 + CONSTANT MEMORY. The only change from v1: the substitution score comes
// from a 5x5 table in __constant__ memory (c_score[code_a * 5 + code_b]) instead
// of the inline comparison (a == b ? MATCH : MISMATCH).
//
// Why a table at all: it lets the same kernel use any substitution matrix
// (e.g. transition/transversion weights for DNA, BLOSUM62 for proteins) without
// recompiling. Constant memory is the natural home: tiny, read-only, cached.
//
// Expected effect on speed (to be confirmed with Nsight Compute): small or even
// negative. The constant cache is fast only when all threads of a warp read the
// SAME address (broadcast). Here each thread looks up its own (a_i, b_j) pair, so
// a warp touches up to 5 different entries and the reads are serialised, while
// the comparison it replaces cost a single instruction.
#include "sw_gpu.h"

namespace {

constexpr int kThreads = 128;  // same as v0/v1 for a fair comparison

// Substitution table, filled once from the host with the rule in sw_common.h.
__constant__ int c_score[sw::ALPHABET * sw::ALPHABET];

void upload_score_table() {
    static bool done = false;  // done in the untimed warm-up run
    if (done) return;
    int h[sw::ALPHABET * sw::ALPHABET];
    for (int x = 0; x < sw::ALPHABET; ++x)
        for (int y = 0; y < sw::ALPHABET; ++y) h[x * sw::ALPHABET + y] = (x == y) ? sw::MATCH : sw::MISMATCH;
    CUDA_CHECK(cudaMemcpyToSymbol(c_score, h, sizeof(h)));
    done = true;
}

__global__ void sw_kernel_v2(DeviceBatch d) {
    extern __shared__ int smem[];  // 3 * (max_a + 1) ints, sized at launch

    const int pair = blockIdx.x;
    const int n = d.a_len[pair];
    const int m = d.b_len[pair];
    const uint8_t* a = d.a + d.a_off[pair];
    const uint8_t* b = d.b + d.b_off[pair];

    const int stride = d.max_a + 1;
    int* prev2 = smem;               // diagonal k-2
    int* prev1 = smem + stride;      // diagonal k-1
    int* cur = smem + 2 * stride;    // diagonal k

    if (threadIdx.x == 0) d.scores[pair] = 0;
    __syncthreads();

    int best = 0;
    for (int k = 2; k <= n + m; ++k) {
        const int i_lo = max(1, k - m);
        const int i_hi = min(n, k - 1);
        for (int i = i_lo + threadIdx.x; i <= i_hi; i += blockDim.x) {
            const int j = k - i;
            const int s = c_score[a[i - 1] * sw::ALPHABET + b[j - 1]];  // constant-memory lookup
            const int h_diag = (i > 1 && j > 1) ? prev2[i - 1] : 0;
            const int h_up = (i > 1) ? prev1[i - 1] : 0;
            const int h_left = (j > 1) ? prev1[i] : 0;
            int h = max(0, h_diag + s);
            h = max(h, h_up + sw::GAP);
            h = max(h, h_left + sw::GAP);
            cur[i] = h;
            best = max(best, h);
        }
        __syncthreads();
        int* t = prev2;
        prev2 = prev1;
        prev1 = cur;
        cur = t;
    }
    atomicMax(&d.scores[pair], best);
}

// Allow more than the default 48 KB of dynamic shared memory when needed.
// Done once (in the untimed warm-up run), not on every timed call.
void configure_smem(size_t bytes) {
    static size_t configured = 48 * 1024;
    static int optin_max = -1;
    if (bytes <= configured) return;
    if (optin_max < 0) {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&optin_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    }
    if (bytes > size_t(optin_max))
        sw::die("v2: sequence too long for shared memory (" + std::to_string(bytes) + " B needed, " +
                std::to_string(optin_max) + " B available); use stage two for long pairs");
    CUDA_CHECK(cudaFuncSetAttribute(sw_kernel_v2, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    configured = bytes;
}

}  // namespace

GpuResult sw_gpu_v2(const sw::PackedBatch& hb, int* scores_host) {
    return run_simple(hb, scores_host, [](const DeviceBatch& d) {
        const size_t smem_bytes = size_t(3) * (d.max_a + 1) * sizeof(int);
        configure_smem(smem_bytes);
        upload_score_table();
        sw_kernel_v2<<<d.n, kThreads, smem_bytes>>>(d);
    });
}
