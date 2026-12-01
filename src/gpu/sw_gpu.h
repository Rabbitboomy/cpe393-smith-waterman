// sw_gpu.h — one entry per kernel version. Each version lives in its own file
// (gpu_v0.cu ... gpu_v4.cu).
//
// Contract for every version:
//   - input  : host PackedBatch (codes 0..4, see sw_common.h)
//   - output : scores_host[i] = best SW score of pair i, input order
//   - return : GpuResult{kernel_ms, total_ms}
#pragma once

#include "gpu_common.cuh"

GpuResult sw_gpu_v0(const sw::PackedBatch& hb, int* scores_host);  // anti-diagonal, global memory
GpuResult sw_gpu_v1(const sw::PackedBatch& hb, int* scores_host);  // shared-memory diagonals
GpuResult sw_gpu_v2(const sw::PackedBatch& hb, int* scores_host);  // constant-memory scoring table
GpuResult sw_gpu_v3(const sw::PackedBatch& hb, int* scores_host);  // warp per pair, warp shuffle
GpuResult sw_gpu_v4(const sw::PackedBatch& hb, int* scores_host);  // v3 kernel, stream pipeline
GpuResult sw_gpu_tiled(const sw::PackedBatch& hb, int* scores_host);  // tiled long-pair wavefront
GpuResult sw_gpu_streamed(const sw::PackedBatch& hb, int* scores_host);  // interleaved upload/kernel issue

// v3 kernel on a (sub)batch already on the device (used by v3 and v4).
// row_scratch: (max_b + 1) ints per pair of the batch, from v3_row_scratch().
int* v3_row_scratch(const DeviceBatch& whole);
void launch_v3(const DeviceBatch& d, int* row_scratch, cudaStream_t stream);
