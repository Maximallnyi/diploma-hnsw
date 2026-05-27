#include "hnsw.hpp"
#include <stdexcept>
#include <cassert>
#include <iostream>

HNSW::HNSW(size_t dimension, size_t max_elements, const Config& config)
    : dimension_(dimension)
    , max_elements_(max_elements)
    , config_(config)
    , entry_point_(0)
    , max_layer_(-1)
    , rng_(42)
{
    data_.reserve(max_elements);
    layers_.reserve(max_elements);
    element_levels_.reserve(max_elements);
}

HNSW::HNSW(HNSW&& o) noexcept
    : dimension_(o.dimension_)
    , max_elements_(o.max_elements_)
    , config_(o.config_)
    , entry_point_(o.entry_point_)
    , max_layer_(o.max_layer_)
    , data_(std::move(o.data_))
    , layers_(std::move(o.layers_))
    , element_levels_(std::move(o.element_levels_))
    , global_ops_(o.global_ops_)
    , rng_(std::move(o.rng_))
{
    o.max_layer_ = -1;
}

dist_t HNSW::distance(const std::vector<float>& a,
                      const std::vector<float>& b,
                      OperationCounter* ops) const
{
    if (ops) ops->distance_computations.fetch_add(1, std::memory_order_relaxed);
    else     global_ops_.distance_computations.fetch_add(1, std::memory_order_relaxed);

    dist_t s = 0.f;
    for (size_t i = 0; i < dimension_; ++i) {
        dist_t d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

dist_t HNSW::distance(idx_t a, idx_t b) const {
    return distance(data_[a], data_[b], nullptr);
}

int HNSW::getRandomLevel() {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(rng_);
    if (r <= 0.0) r = 1e-10;
    
    int level = (int)(-std::log2(r) * config_.ml) + 1;
    return level;  
}

HNSW::SearchResult HNSW::searchLayer_(
    const std::vector<float>& query,
    size_t ef,
    int layer,
    const std::vector<idx_t>& enter_points,
    OperationCounter& ops) const
{
    
    using Pair = std::pair<dist_t, idx_t>;
    std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> candidates;
    
    std::priority_queue<Pair> observed; 
    std::unordered_set<idx_t> visited;

    for (idx_t ep : enter_points) {
        if (ep >= data_.size()) continue;
        if (visited.count(ep)) continue;
        visited.insert(ep);
        dist_t d = distance(query, data_[ep], &ops);
        candidates.push({d, ep});
        observed.push({d, ep});
    }

    if (candidates.empty()) return {};

    while (!candidates.empty()) {
        auto [c_dist, c_id] = candidates.top();
        candidates.pop();

        
        if (observed.size() >= ef && c_dist > observed.top().first)
            break;

        ops.hops.fetch_add(1, std::memory_order_relaxed);
        if (c_id < layers_.size() && layer < (int)layers_[c_id].size()) {
            for (idx_t nb : layers_[c_id][layer]) {
                if (visited.count(nb)) continue;
                visited.insert(nb);
                dist_t d = distance(query, data_[nb], &ops);

                if (observed.size() < ef || d < observed.top().first) {
                    candidates.push({d, nb});
                    observed.push({d, nb});
                    if (observed.size() > ef) observed.pop();
                }
            }
        }
    }

    
    std::vector<Neighbor> result;
    result.reserve(observed.size());
    while (!observed.empty()) {
        auto [d, id] = observed.top();
        observed.pop();
        result.push_back({id, d});
    }
    std::reverse(result.begin(), result.end()); 
    SearchResult sr;
    sr.neighbors = std::move(result);
    return sr;
}

HNSW::SearchResult HNSW::searchLayerFrom(
    const std::vector<float>& query,
    size_t ef,
    int layer,
    const std::vector<idx_t>& enter_points,
    OperationCounter& ops) const
{
    if (layers_.empty() || layer > max_layer_ || enter_points.empty())
        return {};
    return searchLayer_(query, ef, layer, enter_points, ops);
}

std::vector<std::pair<dist_t, idx_t>> HNSW::searchKnn(
    const std::vector<float>& query,
    size_t k,
    size_t ef,
    OperationCounter& ops) const
{
    if (layers_.empty() || max_layer_ < 0) return {};

    
    std::vector<idx_t> ep = {entry_point_};

    for (int layer = max_layer_; layer > 0; --layer) {
        
        auto sr = searchLayer_(query, 1, layer, ep, ops);
        if (!sr.neighbors.empty())
            ep = {sr.neighbors[0].id};
    }

    
    size_t search_ef = std::max(ef, k);
    auto sr = searchLayer_(query, search_ef, 0, ep, ops);

    std::vector<std::pair<dist_t, idx_t>> result;
    size_t take = std::min(k, sr.neighbors.size());
    result.reserve(take);
    for (size_t i = 0; i < take; ++i)
        result.push_back({sr.neighbors[i].distance, sr.neighbors[i].id});
    return result;
}

void HNSW::addPoint(const std::vector<float>& point, idx_t id) {
    OperationCounter dummy;
    addPoint(point, id, dummy);
    global_ops_ += dummy;
}

void HNSW::addPoint(const std::vector<float>& point, idx_t id, OperationCounter& ops) {
    
    if (id >= (idx_t)data_.size()) {
        data_.resize(id + 1);
        layers_.resize(id + 1);
        element_levels_.resize(id + 1, -1);
    }
    data_[id] = point;

    int level = getRandomLevel(); 
    element_levels_[id] = level;
    layers_[id].resize(level); 

    if (max_layer_ < 0) {
        
        max_layer_ = level - 1;
        entry_point_ = id;
        return;
    }

    
    std::vector<idx_t> ep = {entry_point_};
    for (int lyr = max_layer_; lyr >= level; --lyr) {
        auto sr = searchLayer_(point, 1, lyr, ep, ops);
        if (!sr.neighbors.empty())
            ep = {sr.neighbors[0].id};
    }

    
    for (int lyr = std::min(level, max_layer_ + 1) - 1; lyr >= 0; --lyr) {
        size_t M = (lyr == 0) ? config_.M0 : config_.M;
        size_t candidates_ef = std::max(config_.ef_construction, M * 2);

        auto sr = searchLayer_(point, candidates_ef, lyr, ep, ops);

        
        std::vector<idx_t> chosen;
        if (config_.use_heuristic)
            chosen = selectNeighborsHeuristic(point, sr.neighbors, M);
        else
            chosen = selectNeighborsSimple(sr.neighbors, M);

        
        layers_[id][lyr] = chosen;

        
        for (idx_t nb : chosen) {
            if (nb >= (idx_t)layers_.size() || lyr >= (int)layers_[nb].size()) continue;
            auto& nb_edges = layers_[nb][lyr];

            
            if (std::find(nb_edges.begin(), nb_edges.end(), id) == nb_edges.end()) {
                nb_edges.push_back(id);
                if (nb_edges.size() > M) {
                    
                    std::vector<Neighbor> cands;
                    cands.reserve(nb_edges.size());
                    for (idx_t n_id : nb_edges) {
                        dist_t d = distance(data_[nb], data_[n_id], &ops);
                        cands.push_back({n_id, d});
                    }
                    std::sort(cands.begin(), cands.end());
                    std::vector<idx_t> shrunk;
                    if (config_.use_heuristic)
                        shrunk = selectNeighborsHeuristic(data_[nb], cands, M);
                    else
                        shrunk = selectNeighborsSimple(cands, M);
                    layers_[nb][lyr] = shrunk;
                }
            }
        }

        
        ep.clear();
        for (auto& nb : sr.neighbors) ep.push_back(nb.id);
    }

    
    if (level > max_layer_ + 1) {
        max_layer_ = level - 1;
        entry_point_ = id;
    }
}

void HNSW::addPointWithLevel(const std::vector<float>& point, idx_t id, int level) {
    if (id >= (idx_t)data_.size()) {
        data_.resize(id + 1);
        layers_.resize(id + 1);
        element_levels_.resize(id + 1, -1);
    }
    data_[id] = point;
    element_levels_[id] = level;
    layers_[id].resize(level); 

    if (level - 1 > max_layer_) {
        max_layer_ = level - 1;
        entry_point_ = id;
    }
}

void HNSW::setNeighbors(idx_t id, int layer, const std::vector<idx_t>& neighbors) {
    if (id < (idx_t)layers_.size() && layer < (int)layers_[id].size())
        layers_[id][layer] = neighbors;
}

std::vector<idx_t> HNSW::selectNeighborsHeuristic(
    const std::vector<float>& query,
    const std::vector<Neighbor>& candidates,
    size_t M) const
{
    
    std::vector<Neighbor> sorted = candidates;
    std::sort(sorted.begin(), sorted.end()); 

    std::vector<idx_t> result;
    result.reserve(M);

    for (const auto& e : sorted) {
        if (result.size() >= M) break;
        bool keep = true;
        for (idx_t r : result) {
            
            dist_t d_v_w = distance(data_[e.id], data_[r], nullptr);
            if (d_v_w <= e.distance) { 
                keep = false;
                break;
            }
        }
        if (keep) result.push_back(e.id);
    }

    
    if (result.size() < M) {
        std::unordered_set<idx_t> in_result(result.begin(), result.end());
        for (const auto& e : sorted) {
            if (result.size() >= M) break;
            if (!in_result.count(e.id)) {
                result.push_back(e.id);
                in_result.insert(e.id);
            }
        }
    }
    return result;
}

std::vector<idx_t> HNSW::selectNeighborsSimple(
    const std::vector<Neighbor>& candidates,
    size_t M) const
{
    std::vector<Neighbor> sorted = candidates;
    std::sort(sorted.begin(), sorted.end());
    std::vector<idx_t> result;
    size_t take = std::min(M, sorted.size());
    for (size_t i = 0; i < take; ++i) result.push_back(sorted[i].id);
    return result;
}

std::vector<std::pair<dist_t, idx_t>> HNSW::beamSearch(
    const HNSW& graph,
    int layer,
    const std::vector<float>& query,
    size_t k,
    const std::vector<idx_t>& eps,
    size_t ef,
    OperationCounter& ops) const
{
    if (eps.empty()) return {};
    
    auto sr = graph.searchLayerFrom(query, ef, layer, eps, ops);

    std::vector<std::pair<dist_t, idx_t>> result;
    size_t take = std::min(k, sr.neighbors.size());
    result.reserve(take);
    for (size_t i = 0; i < take; ++i)
        result.push_back({sr.neighbors[i].distance, sr.neighbors[i].id});
    return result;
}
