#pragma once
#include <vector>
#include <queue>
#include <unordered_set>
#include <random>
#include <atomic>
#include <cmath>
#include <memory>
#include <algorithm>
#include <limits>

using idx_t  = unsigned int;
using dist_t = float;

struct OperationCounter {
    std::atomic<size_t> distance_computations{0};
    std::atomic<size_t> hops{0};

    OperationCounter() = default;

    OperationCounter(const OperationCounter& o) {
        distance_computations.store(o.distance_computations.load());
        hops.store(o.hops.load());
    }
    OperationCounter& operator=(const OperationCounter& o) {
        if (this != &o) {
            distance_computations.store(o.distance_computations.load());
            hops.store(o.hops.load());
        }
        return *this;
    }
    OperationCounter& operator+=(const OperationCounter& o) {
        distance_computations.fetch_add(o.distance_computations.load());
        hops.fetch_add(o.hops.load());
        return *this;
    }
};

class HNSW {
public:
    struct Neighbor {
        idx_t  id;
        dist_t distance;
        bool operator<(const Neighbor& o) const { return distance < o.distance; }
        bool operator>(const Neighbor& o) const { return distance > o.distance; }
    };

    struct SearchResult {
        std::vector<Neighbor> neighbors; 
    };

    struct Config {
        size_t M              = 16;
        size_t M0             = 32;
        size_t ef_construction = 200;
        double ml             = 1.0 / std::log(16.0);
        bool   use_heuristic  = true;
    };

    HNSW(size_t dimension, size_t max_elements, const Config& config);
    ~HNSW() = default;
    HNSW(const HNSW&) = delete;
    HNSW& operator=(const HNSW&) = delete;
    HNSW(HNSW&& other) noexcept;
    HNSW& operator=(HNSW&&) = delete;

    
    dist_t distance(const std::vector<float>& a,
                    const std::vector<float>& b,
                    OperationCounter* ops = nullptr) const;
    dist_t distance(idx_t a, idx_t b) const;
    dist_t calcDistance(const std::vector<float>& a,
                        const std::vector<float>& b) const {
        return distance(a, b, nullptr);
    }

    
    void addPoint(const std::vector<float>& point, idx_t id);
    void addPoint(const std::vector<float>& point, idx_t id, OperationCounter& ops);

    
    
    void addPointWithLevel(const std::vector<float>& point, idx_t id, int level);

    
    void setNeighbors(idx_t id, int layer, const std::vector<idx_t>& neighbors);

    

    
    std::vector<std::pair<dist_t, idx_t>> searchKnn(
        const std::vector<float>& query,
        size_t k,
        size_t ef,
        OperationCounter& ops) const;

    
    
    SearchResult searchLayerFrom(
        const std::vector<float>& query,
        size_t ef,
        int layer,
        const std::vector<idx_t>& enter_points,
        OperationCounter& ops) const;

    
    
    std::vector<std::pair<dist_t, idx_t>> beamSearch(
        const HNSW& graph,
        int layer,
        const std::vector<float>& query,
        size_t k,
        const std::vector<idx_t>& eps,
        size_t ef,
        OperationCounter& ops) const;

    

    
    std::vector<idx_t> selectNeighborsHeuristic(
        const std::vector<float>& query,
        const std::vector<Neighbor>& candidates,
        size_t M) const;

    
    std::vector<idx_t> selectNeighborsSimple(
        const std::vector<Neighbor>& candidates,
        size_t M) const;

    
    size_t size()        const { return data_.size(); }
    size_t dimension()   const { return dimension_; }
    int    maxLevel()    const { return max_layer_; }
    int    getMaxLayer() const { return max_layer_; }
    idx_t  getEntryPoint() const { return entry_point_; }
    Config config()      const { return config_; }

    std::vector<float> getData(idx_t id) const { return data_[id]; }
    int getLevel(idx_t id) const { return element_levels_[id]; }

    std::vector<idx_t> getNeighbors(idx_t id, int layer) const {
        if (id < layers_.size() && layer < (int)layers_[id].size())
            return layers_[id][layer];
        return {};
    }

    OperationCounter getOperations() const { return global_ops_; }
    void resetOperations() {
        global_ops_.distance_computations.store(0);
        global_ops_.hops.store(0);
    }

private:
    int getRandomLevel();

    
    
    SearchResult searchLayer_(
        const std::vector<float>& query,
        size_t ef,
        int layer,
        const std::vector<idx_t>& enter_points,
        OperationCounter& ops) const;

    size_t dimension_;
    size_t max_elements_;
    Config config_;

    idx_t entry_point_;
    int   max_layer_;

    std::vector<std::vector<float>>              data_;
    std::vector<std::vector<std::vector<idx_t>>> layers_; 
    std::vector<int>                             element_levels_;

    mutable OperationCounter global_ops_;
    mutable std::mt19937     rng_;
};
