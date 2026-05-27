#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>
#include <cstdint>

namespace Dataset {

inline std::vector<std::vector<float>> loadFvecs(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open: " + path);
    std::vector<std::vector<float>> data;
    int dim;
    while (in.read(reinterpret_cast<char*>(&dim), 4)) {
        std::vector<float> vec(dim);
        in.read(reinterpret_cast<char*>(vec.data()), dim * sizeof(float));
        data.push_back(std::move(vec));
    }
    return data;
}

inline std::vector<std::vector<uint32_t>> loadIvecs(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open: " + path);
    std::vector<std::vector<uint32_t>> data;
    int dim;
    while (in.read(reinterpret_cast<char*>(&dim), 4)) {
        std::vector<int32_t> tmp(dim);
        in.read(reinterpret_cast<char*>(tmp.data()), dim * sizeof(int32_t));
        std::vector<uint32_t> vec(tmp.begin(), tmp.end());
        data.push_back(std::move(vec));
    }
    return data;
}

}
