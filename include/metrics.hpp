#pragma once
#include <vector>
#include <cstdint>

namespace Metrics {

double computeRecall(
    const std::vector<std::vector<uint32_t>>& groundtruth,
    const std::vector<std::vector<uint32_t>>& results,
    size_t k);

}
