// CPU alignment recovery: find a local alignment's endpoints with rolling rows,
// then recover its path by Hirschberg's linear-space global alignment algorithm.
#include "cpu_sw.h"

#include <limits>
#include <string_view>
#include <utility>

namespace {

struct Cell {
    int score = 0;
    size_t a_start = 0, b_start = 0;
};

std::vector<int> global_row(std::string_view a, std::string_view b, bool reverse) {
    std::vector<int> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) prev[j] = int(j) * sw::GAP;
    for (size_t i = 1; i <= a.size(); ++i) {
        cur[0] = int(i) * sw::GAP;
        const char ai = a[reverse ? a.size() - i : i - 1];
        for (size_t j = 1; j <= b.size(); ++j) {
            const char bj = b[reverse ? b.size() - j : j - 1];
            cur[j] = std::max({prev[j - 1] + sw::score(ai, bj),
                               prev[j] + sw::GAP, cur[j - 1] + sw::GAP});
        }
        prev.swap(cur);
    }
    return prev;
}

void recover_global(std::string_view a, std::string_view b, std::string& out_a, std::string& out_b) {
    if (a.empty()) {
        out_a.append(b.size(), '-');
        out_b.append(b.data(), b.size());
        return;
    }
    if (b.empty()) {
        out_a.append(a.data(), a.size());
        out_b.append(a.size(), '-');
        return;
    }
    if (a.size() == 1) {
        // One dimension is one: this traceback table still uses linear space.
        const size_t width = b.size() + 1;
        std::vector<int> h((a.size() + 1) * width);
        for (size_t i = 0; i <= a.size(); ++i) h[i * width] = int(i) * sw::GAP;
        for (size_t j = 0; j <= b.size(); ++j) h[j] = int(j) * sw::GAP;
        for (size_t i = 1; i <= a.size(); ++i)
            for (size_t j = 1; j <= b.size(); ++j)
                h[i * width + j] = std::max({h[(i - 1) * width + j - 1] + sw::score(a[i - 1], b[j - 1]),
                                            h[(i - 1) * width + j] + sw::GAP,
                                            h[i * width + j - 1] + sw::GAP});
        std::string ra, rb;
        size_t i = a.size(), j = b.size();
        while (i || j) {
            const int value = h[i * width + j];
            if (i && j && value == h[(i - 1) * width + j - 1] + sw::score(a[i - 1], b[j - 1])) {
                ra += a[--i]; rb += b[--j];
            } else if (i && value == h[(i - 1) * width + j] + sw::GAP) {
                ra += a[--i]; rb += '-';
            } else {
                ra += '-'; rb += b[--j];
            }
        }
        out_a.append(ra.rbegin(), ra.rend());
        out_b.append(rb.rbegin(), rb.rend());
        return;
    }
    const size_t mid = a.size() / 2;
    size_t split = 0;
    {
        // Destroy the two score rows before recursing: O(m), not O(m log n).
        const auto forward = global_row(a.substr(0, mid), b, false);
        const auto backward = global_row(a.substr(mid), b, true);
        int best = std::numeric_limits<int>::min();
        for (size_t j = 0; j <= b.size(); ++j) {
            const int value = forward[j] + backward[b.size() - j];
            if (value > best) { best = value; split = j; }
        }
    }
    recover_global(a.substr(0, mid), b.substr(0, split), out_a, out_b);
    recover_global(a.substr(mid), b.substr(split), out_a, out_b);
}

}  // namespace

SwAlignment sw_align_cpu(const std::string& a, const std::string& b) {
    SwAlignment result;
    {
        std::vector<Cell> prev(b.size() + 1), cur(b.size() + 1);
        for (size_t j = 0; j <= b.size(); ++j) prev[j] = {0, 0, j};
        for (size_t i = 1; i <= a.size(); ++i) {
            cur[0] = {0, i, 0};
            for (size_t j = 1; j <= b.size(); ++j) {
                Cell chosen{0, i, j};
                auto consider = [&](const Cell& from, int delta) {
                    if (from.score + delta > chosen.score)
                        chosen = {from.score + delta, from.a_start, from.b_start};
                };
                consider(prev[j - 1], sw::score(a[i - 1], b[j - 1]));
                consider(prev[j], sw::GAP);
                consider(cur[j - 1], sw::GAP);
                cur[j] = chosen;
                if (chosen.score > result.score) {
                    result.score = chosen.score;
                    result.a_start = chosen.a_start; result.a_end = i;
                    result.b_start = chosen.b_start; result.b_end = j;
                }
            }
            prev.swap(cur);
        }
    }
    if (result.score)
        recover_global(std::string_view(a).substr(result.a_start, result.a_end - result.a_start),
                       std::string_view(b).substr(result.b_start, result.b_end - result.b_start),
                       result.aligned_a, result.aligned_b);
    return result;
}

void sw_write_tracebacks(const std::string& path, const std::vector<sw::Pair>& pairs,
                         const std::vector<int>& scores) {
    std::ofstream out(path, std::ios::binary);
    if (!out) sw::die("cannot open traceback output " + path);
    out << "pair_id\tscore\ta_start\ta_end\tb_start\tb_end\taligned_a\taligned_b\n";
    for (size_t i = 0; i < pairs.size(); ++i) {
        const auto a = sw_align_cpu(pairs[i].a, pairs[i].b);
        if (a.score != scores[i]) sw::die("CPU traceback score differs for pair " + pairs[i].id);
        out << pairs[i].id << '\t' << a.score << '\t' << a.a_start << '\t' << a.a_end << '\t'
            << a.b_start << '\t' << a.b_end << '\t' << a.aligned_a << '\t' << a.aligned_b << '\n';
    }
    if (!out) sw::die("failed writing traceback output " + path);
}
