// gpu_v4.cu — stream pipeline using the v3 kernel.
// v3 kernel + STREAMS. A large batch is split into chunks of >= kMinChunk pairs
// (at most kMaxChunks), issued round-robin on kStreams CUDA streams. Each chunk does
//     H2D (its sequences + offsets)  ->  v3 kernel  ->  D2H (its scores)
// on its own stream, so while chunk c computes, chunk c+1's input is already
// being copied. Host buffers are pinned (cudaMallocHost), which async copies
// need in order to overlap with kernels.
//
// A warp's runtime does not shrink with the batch, so small chunks underuse the
// GPU. Batches below 2 * kMinChunk run as a single chunk.
// Transfers are only ~2% of the runtime here, which bounds what overlap can save.
//
// Hardware note: the RTX 5060 Laptop has ONE copy engine (asyncEngineCount = 1),
// so copies overlap with kernels but H2D and D2H cannot overlap each other.
//
// Timing (differs from run_simple):
//   total_ms  = start of the first H2D -> end of the last D2H (whole pipeline)
//   kernel_ms = SUM of the per-chunk kernel times (events around each launch);
//               with overlap this can exceed the kernels' wall time.
//
// Device layout: device arrays have the size of the whole batch; chunk c copies
// its slice into the same positions. Offsets in a_off/b_off are global, so the
// kernel only needs pointers shifted by the chunk's first pair.
#include <cstring>
#include <vector>

#include "sw_gpu.h"

namespace {

constexpr int kStreams = 3;
constexpr int kMaxChunks = 4;
constexpr int kMinChunk = 1024;  // pairs

struct Chunk {
    int p0 = 0, n = 0;        // first pair, number of pairs
    size_t a0 = 0, a_len = 0; // byte range of sequence a data
    size_t b0 = 0, b_len = 0; // byte range of sequence b data
};

// Everything that is set up once (in the untimed warm-up run) and reused.
struct Pipeline {
    const sw::PackedBatch* src = nullptr;
    std::vector<Chunk> chunks;
    uint8_t* h_a = nullptr;   // pinned host copies of the batch
    uint8_t* h_b = nullptr;
    int *h_aoff = nullptr, *h_alen = nullptr, *h_boff = nullptr, *h_blen = nullptr, *h_scores = nullptr;
    DeviceBatch d;
    int* row_scratch = nullptr;
    cudaStream_t streams[kStreams] = {};
    std::vector<cudaEvent_t> k_begin, k_end;
    cudaEvent_t t_begin = nullptr, t_end = nullptr;
};

Pipeline g;  // freed by the OS at process exit (one batch per process)

void setup(const sw::PackedBatch& hb) {
    if (g.src == &hb) return;  // already set up for this batch
    const int n = int(hb.n());
    const size_t ni = sizeof(int) * n;

    CUDA_CHECK(cudaMallocHost(&g.h_a, hb.a.size()));
    CUDA_CHECK(cudaMallocHost(&g.h_b, hb.b.size()));
    CUDA_CHECK(cudaMallocHost(&g.h_aoff, ni));
    CUDA_CHECK(cudaMallocHost(&g.h_alen, ni));
    CUDA_CHECK(cudaMallocHost(&g.h_boff, ni));
    CUDA_CHECK(cudaMallocHost(&g.h_blen, ni));
    CUDA_CHECK(cudaMallocHost(&g.h_scores, ni));
    std::memcpy(g.h_a, hb.a.data(), hb.a.size());
    std::memcpy(g.h_b, hb.b.data(), hb.b.size());
    std::memcpy(g.h_aoff, hb.a_off.data(), ni);
    std::memcpy(g.h_alen, hb.a_len.data(), ni);
    std::memcpy(g.h_boff, hb.b_off.data(), ni);
    std::memcpy(g.h_blen, hb.b_len.data(), ni);

    g.d = alloc_device(hb);
    g.row_scratch = v3_row_scratch(g.d);

    const int nchunks = std::max(1, std::min(kMaxChunks, n / kMinChunk));
    for (int c = 0; c < nchunks; ++c) {
        Chunk ch;
        ch.p0 = int(int64_t(n) * c / nchunks);
        const int p1 = int(int64_t(n) * (c + 1) / nchunks);
        ch.n = p1 - ch.p0;
        ch.a0 = size_t(hb.a_off[ch.p0]);
        ch.a_len = size_t(hb.a_off[p1 - 1] + hb.a_len[p1 - 1]) - ch.a0;
        ch.b0 = size_t(hb.b_off[ch.p0]);
        ch.b_len = size_t(hb.b_off[p1 - 1] + hb.b_len[p1 - 1]) - ch.b0;
        g.chunks.push_back(ch);
    }
    for (auto& s : g.streams) CUDA_CHECK(cudaStreamCreate(&s));
    g.k_begin.resize(nchunks);
    g.k_end.resize(nchunks);
    for (int c = 0; c < nchunks; ++c) {
        CUDA_CHECK(cudaEventCreate(&g.k_begin[c]));
        CUDA_CHECK(cudaEventCreate(&g.k_end[c]));
    }
    CUDA_CHECK(cudaEventCreate(&g.t_begin));
    CUDA_CHECK(cudaEventCreate(&g.t_end));
    g.src = &hb;
}

}  // namespace

static GpuResult run_pipeline(const sw::PackedBatch& hb, int* scores_host, bool interleave) {
    setup(hb);
    DeviceBatch& d = g.d;

    // Legacy default stream: t_begin waits for nothing pending, and the blocking
    // streams below start only after it; t_end waits for all of them.
    CUDA_CHECK(cudaEventRecord(g.t_begin, 0));
    const size_t nch = g.chunks.size();

    auto upload = [&](size_t c) {
        const Chunk& ch = g.chunks[c];
        cudaStream_t s = g.streams[c % kStreams];
        const size_t ni = sizeof(int) * ch.n;
        CUDA_CHECK(cudaMemcpyAsync(d.a + ch.a0, g.h_a + ch.a0, ch.a_len, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d.b + ch.b0, g.h_b + ch.b0, ch.b_len, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d.a_off + ch.p0, g.h_aoff + ch.p0, ni, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d.a_len + ch.p0, g.h_alen + ch.p0, ni, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d.b_off + ch.p0, g.h_boff + ch.p0, ni, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d.b_len + ch.p0, g.h_blen + ch.p0, ni, cudaMemcpyHostToDevice, s));
    };
    auto launch = [&](size_t c) {
        const Chunk& ch = g.chunks[c];
        cudaStream_t s = g.streams[c % kStreams];
        DeviceBatch view = d;  // the chunk's pairs: same sequence arrays, shifted per-pair arrays
        view.a_off = d.a_off + ch.p0;
        view.a_len = d.a_len + ch.p0;
        view.b_off = d.b_off + ch.p0;
        view.b_len = d.b_len + ch.p0;
        view.scores = d.scores + ch.p0;
        view.n = ch.n;
        CUDA_CHECK(cudaEventRecord(g.k_begin[c], s));
        launch_v3(view, g.row_scratch + size_t(ch.p0) * (d.max_b + 1), s);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(g.k_end[c], s));
    };
    if (interleave) {
        // Launch each chunk immediately after its upload. Downloads stay last
        // so they cannot block later uploads on a single copy engine.
        for (size_t c = 0; c < nch; ++c) { upload(c); launch(c); }
    } else {
        // Preserve the breadth-first schedule used for the recorded v4 results.
        for (size_t c = 0; c < nch; ++c) upload(c);
        for (size_t c = 0; c < nch; ++c) launch(c);
    }
    for (size_t c = 0; c < nch; ++c) {
        const Chunk& ch = g.chunks[c];
        cudaStream_t s = g.streams[c % kStreams];
        CUDA_CHECK(cudaMemcpyAsync(g.h_scores + ch.p0, d.scores + ch.p0, sizeof(int) * ch.n,
                                   cudaMemcpyDeviceToHost, s));
    }
    CUDA_CHECK(cudaEventRecord(g.t_end, 0));
    CUDA_CHECK(cudaEventSynchronize(g.t_end));

    GpuResult r;
    CUDA_CHECK(cudaEventElapsedTime(&r.total_ms, g.t_begin, g.t_end));
    for (size_t c = 0; c < g.chunks.size(); ++c) {
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, g.k_begin[c], g.k_end[c]));
        r.kernel_ms += ms;
    }
    std::memcpy(scores_host, g.h_scores, sizeof(int) * hb.n());
    return r;
}

GpuResult sw_gpu_v4(const sw::PackedBatch& hb, int* scores_host) {
    return run_pipeline(hb, scores_host, false);
}

GpuResult sw_gpu_streamed(const sw::PackedBatch& hb, int* scores_host) {
    return run_pipeline(hb, scores_host, true);
}
