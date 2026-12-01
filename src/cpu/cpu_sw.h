#pragma once
#include <string>

#include "sw_common.h"

// Best local-alignment score of a vs b (match +2, mismatch -1, gap -2).
int sw_score_cpu(const std::string& a, const std::string& b);

struct SwAlignment {
    int score = 0;
    size_t a_start = 0, a_end = 0, b_start = 0, b_end = 0;
    std::string aligned_a, aligned_b;
};

// Exact local alignment with O(len_b) working memory plus the output strings.
// Coordinates are zero-based, half-open. Recovery is separate from score timing.
SwAlignment sw_align_cpu(const std::string& a, const std::string& b);
void sw_write_tracebacks(const std::string& path, const std::vector<sw::Pair>& pairs,
                         const std::vector<int>& scores);
