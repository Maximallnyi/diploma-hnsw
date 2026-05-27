#pragma once

#include "hnsw.hpp"
#include <fstream>
#include <stdexcept>
#include <cstring>
#include <string>

namespace GraphIO {

static constexpr char MAGIC[8] = {'H','N','S','W','B','I','N','\0'};
static constexpr uint64_t VERSION = 1;

inline void save(const HNSW& g, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open for write: " + path);

    auto write64 = [&](uint64_t v){ out.write(reinterpret_cast<const char*>(&v), 8); };
    auto write32 = [&](uint32_t v){ out.write(reinterpret_cast<const char*>(&v), 4); };

    out.write(MAGIC, 8);
    write64(VERSION);

    uint64_t n         = g.size();
    uint64_t dim       = g.dimension();
    uint64_t max_layer = (uint64_t)(int64_t)g.getMaxLayer();
    uint64_t ep        = g.getEntryPoint();
    uint64_t M         = g.config().M;
    uint64_t M0        = g.config().M0;

    write64(n);
    write64(dim);
    write64(max_layer);
    write64(ep);
    write64(M);
    write64(M0);

    for (idx_t i = 0; i < (idx_t)n; ++i) {
        int32_t lvl = g.getLevel(i);
        out.write(reinterpret_cast<const char*>(&lvl), 4);

        auto vec = g.getData(i);
        out.write(reinterpret_cast<const char*>(vec.data()), (std::streamsize)(dim * sizeof(float)));

        for (int l = 0; l < lvl; ++l) {
            auto nbs = g.getNeighbors(i, l);
            write32((uint32_t)nbs.size());
            for (idx_t nb : nbs) write32((uint32_t)nb);
        }
    }
    if (!out) throw std::runtime_error("Write error: " + path);
}

inline std::unique_ptr<HNSW> load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open for read: " + path);

    auto read64 = [&]() -> uint64_t {
        uint64_t v; in.read(reinterpret_cast<char*>(&v), 8); return v;
    };
    auto read32 = [&]() -> uint32_t {
        uint32_t v; in.read(reinterpret_cast<char*>(&v), 4); return v;
    };

    char magic[8];
    in.read(magic, 8);
    if (std::memcmp(magic, MAGIC, 8) != 0)
        throw std::runtime_error("Bad magic in: " + path);

    uint64_t ver = read64();
    if (ver != VERSION)
        throw std::runtime_error("Unsupported version in: " + path);

    uint64_t n         = read64();
    uint64_t dim       = read64();
    uint64_t max_layer = read64();
    uint64_t ep        = read64();
    uint64_t M         = read64();
    uint64_t M0        = read64();

    HNSW::Config cfg;
    cfg.M  = (size_t)M;
    cfg.M0 = (size_t)M0;

    auto g = std::make_unique<HNSW>((size_t)dim, (size_t)n, cfg);

    for (idx_t i = 0; i < (idx_t)n; ++i) {
        int32_t lvl;
        in.read(reinterpret_cast<char*>(&lvl), 4);

        std::vector<float> vec((size_t)dim);
        in.read(reinterpret_cast<char*>(vec.data()), (std::streamsize)(dim * sizeof(float)));

        g->addPointWithLevel(vec, i, lvl);

        for (int l = 0; l < lvl; ++l) {
            uint32_t nb_cnt = read32();
            std::vector<idx_t> nbs(nb_cnt);
            for (uint32_t j = 0; j < nb_cnt; ++j) nbs[j] = (idx_t)read32();
            g->setNeighbors(i, l, nbs);
        }
    }

    if (!in && !in.eof())
        throw std::runtime_error("Read error in: " + path);

    return g;
}

}
