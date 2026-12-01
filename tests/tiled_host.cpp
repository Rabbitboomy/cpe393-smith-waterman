// Host execution of the tile boundary/cell rules. This validates indexing and
// recurrence; it does not emulate CUDA scheduling, barriers, or device memory.
#include "sw_tile.h"

int tiled_host_score(std::string a, std::string b) {
    using namespace sw::tiled;
    if (b.size() > a.size()) a.swap(b);
    const int n = int(a.size()), m = int(b.size());
    const int rows = (n - 1) / TILE + 1, cols = (m - 1) / TILE + 1;
    const size_t edge = size_t(cols) * STRIDE;
    std::vector<int> workspace(4 * edge, -1234567);
    int* prev_bottom = workspace.data();
    int* prev_right = prev_bottom + edge;
    int* next_bottom = prev_right + edge;
    int* next_right = next_bottom + edge;
    int best = 0;
    for (int k = 0; k < rows + cols - 1; ++k) {
        const Wave w = wave_columns(k, rows, cols);
        for (int col = w.first_col; col < w.first_col + w.count; ++col) {
            const int row = k - col;
            const int r0 = row * TILE, c0 = col * TILE;
            const int height = std::min(TILE, n - r0), width = std::min(TILE, m - c0);
            const int* top = row ? prev_bottom + size_t(col) * STRIDE : nullptr;
            const int* left = col ? prev_right + size_t(col - 1) * STRIDE : nullptr;
            int* bottom = next_bottom + size_t(col) * STRIDE;
            int* right = next_right + size_t(col) * STRIDE;
            bottom[0] = left ? left[height] : 0;
            right[0] = top ? top[width] : 0;
            std::vector<int> diagonals(3 * STRIDE, -1234567);
            int* prev2 = diagonals.data();
            int* prev1 = prev2 + STRIDE;
            int* cur = prev1 + STRIDE;
            for (int d = 2; d <= height + width; ++d) {
                const int lo = std::max(1, d - width), hi = std::min(height, d - 1);
                for (int i = lo; i <= hi; ++i) {
                    const int j = d - i;
                    const int h = cell(prev2, prev1, top, left, i, j,
                                       sw::score(a[r0 + i - 1], b[c0 + j - 1]));
                    cur[i] = h;
                    best = std::max(best, h);
                    if (i == height) bottom[j] = h;
                    if (j == width) right[i] = h;
                }
                int* old = prev2; prev2 = prev1; prev1 = cur; cur = old;
            }
        }
        std::swap(prev_bottom, next_bottom);
        std::swap(prev_right, next_right);
    }
    return best;
}

int main(int argc, char** argv) {
    const auto args = sw::parse_args(argc, argv, false);
    const auto pairs = sw::read_pairs(args.in);
    std::vector<int> scores;
    for (const auto& p : pairs) scores.push_back(tiled_host_score(p.a, p.b));
    sw::write_scores(args.out, pairs, scores);
}
