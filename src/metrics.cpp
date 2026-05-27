#include "metrics.hpp"
#include <unordered_set>
#include <algorithm>

namespace Metrics {

double computeRecall(
    const std::vector<std::vector<uint32_t>>& groundtruth,
    const std::vector<std::vector<uint32_t>>& results,
    size_t k)
{
    double total = 0.0;
    size_t n = std::min(groundtruth.size(), results.size());
    for (size_t i = 0; i < n; ++i) {
        std::unordered_set<uint32_t> gt_set(
            groundtruth[i].begin(),
            groundtruth[i].begin() + std::min(k, groundtruth[i].size()));
        size_t found = 0;
        for (size_t j = 0; j < std::min(k, results[i].size()); ++j)
            if (gt_set.count(results[i][j])) ++found;
        total += static_cast<double>(found) / static_cast<double>(k);
    }
    return n > 0 ? total / n : 0.0;
}

}
