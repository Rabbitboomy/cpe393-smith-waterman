// Boundary and cell rules shared by the CUDA tile kernel and its host tests.
#pragma once

#include "sw_common.h"

#ifdef __CUDACC__
#define SW_TILE_HD __host__ __device__
#else
#define SW_TILE_HD
#endif

namespace sw { namespace tiled {

constexpr int TILE = 256;
constexpr int STRIDE = TILE + 1;

struct Wave {
    int first_col, count;
};

SW_TILE_HD inline Wave wave_columns(int wave, int tile_rows, int tile_cols) {
    const int lo = wave >= tile_rows ? wave - tile_rows + 1 : 0;
    const int hi = wave < tile_cols ? wave : tile_cols - 1;
    return {lo, hi - lo + 1};
}

// Null top/left denotes the all-zero outer boundary of the entire SW matrix.
// Non-null edges include element 0 (the tile's upper-left corner).
SW_TILE_HD inline int cell(const int* prev2, const int* prev1, const int* top, const int* left,
                           int i, int j, int substitution) {
    const int diag = i == 1 ? (top ? top[j - 1] : 0)
                           : (j == 1 ? (left ? left[i - 1] : 0) : prev2[i - 1]);
    const int up = i == 1 ? (top ? top[j] : 0) : prev1[i - 1];
    const int west = j == 1 ? (left ? left[i] : 0) : prev1[i];
    int h = diag + substitution;
    if (h < 0) h = 0;
    if (h < up + GAP) h = up + GAP;
    if (h < west + GAP) h = west + GAP;
    return h;
}

} }  // namespace sw::tiled

#undef SW_TILE_HD
