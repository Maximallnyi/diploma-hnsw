#include "merge_algorithms.hpp"
#include <algorithm>
#include <unordered_set>
#include <queue>
#include <iostream>
#include <random>
#include <omp.h>

static std::unique_ptr<HNSW> buildEmptyMerged(
    const std::vector<const HNSW*>& graphs,
    const std::vector<idx_t>& offset,
    const HNSW::Config& cfg)
{
    size_t total = offset.back();
    size_t dim   = graphs[0]->dimension();
    auto result  = std::make_unique<HNSW>(dim, total, cfg);
    for (size_t gi = 0; gi < graphs.size(); ++gi) {
        const HNSW* g = graphs[gi];
        for (idx_t i = 0; i < (idx_t)g->size(); ++i) {
            int lvl = g->getLevel(i);  
            result->addPointWithLevel(g->getData(i), offset[gi] + i, lvl);
        }
    }
    return result;
}

static std::vector<idx_t> makeOffsets(const std::vector<const HNSW*>& gs) {
    std::vector<idx_t> off(gs.size() + 1, 0);
    for (size_t i = 0; i < gs.size(); ++i)
        off[i + 1] = off[i] + (idx_t)gs[i]->size();
    return off;
}

static std::vector<HNSW::Neighbor> originalEdges(
    const HNSW* g, idx_t local_id, int layer, idx_t base_off,
    const HNSW& result, OperationCounter& ops)
{
    std::vector<HNSW::Neighbor> cands;
    const auto& q = result.getData(base_off + local_id);
    for (idx_t nb : g->getNeighbors(local_id, layer)) {
        idx_t gnb = base_off + nb;
        dist_t d  = result.calcDistance(q, result.getData(gnb));
        ops.distance_computations.fetch_add(1, std::memory_order_relaxed);
        cands.push_back({gnb, d});
    }
    return cands;
}

std::unique_ptr<HNSW> NGM::merge(
    const std::vector<std::unique_ptr<HNSW>>& graphs,
    OperationCounter& ops)
{
    if (graphs.empty()) return nullptr;

    std::vector<const HNSW*> gps;
    for (const auto& g : graphs) gps.push_back(g.get());
    auto offset = makeOffsets(gps);
    int max_layer = 0;
    for (const auto* g : gps) max_layer = std::max(max_layer, g->getMaxLayer());

    HNSW::Config cfg = params_.hnsw_config;
    cfg.M = 16; cfg.M0 = 32;

    auto result = buildEmptyMerged(gps, offset, cfg);

    for (int layer = 0; layer <= max_layer; ++layer)
        mergeSingleLayer(*result, gps, layer, ops);

    return result;
}

void NGM::mergeSingleLayer(
    HNSW& result,
    const std::vector<const HNSW*>& graphs,
    int layer,
    OperationCounter& ops)
{
    auto offset = makeOffsets(graphs);
    size_t M    = (layer == 0) ? 32u : 16u;

    
    
    
    for (size_t gi = 0; gi < graphs.size(); ++gi) {
        const HNSW* g = graphs[gi];
        idx_t base    = offset[gi];

        for (idx_t lid = 0; lid < (idx_t)g->size(); ++lid) {
            if (g->getLevel(lid) <= layer) continue; 
            

            idx_t gid        = base + lid;
            const auto& query = result.getData(gid);

            
            std::vector<HNSW::Neighbor> cands = originalEdges(g, lid, layer, base, result, ops);

            
            for (size_t oi = 0; oi < graphs.size(); ++oi) {
                if (oi == gi) continue;
                OperationCounter sops;
                auto sr = graphs[oi]->searchKnn(query, params_.jump_ef, params_.jump_ef, sops);
                ops += sops;
                for (const auto& [d, nb_id] : sr) {
                    if (graphs[oi]->getLevel(nb_id) > layer)
                        cands.push_back({offset[oi] + nb_id, d});
                }
            }

            auto selected = result.selectNeighborsHeuristic(query, cands, M);
            result.setNeighbors(gid, layer, selected);
        }
    }
}

std::unique_ptr<HNSW> IGTM::merge(
    const std::vector<std::unique_ptr<HNSW>>& graphs,
    OperationCounter& ops)
{
    if (graphs.empty()) return nullptr;

    std::vector<const HNSW*> gps;
    for (const auto& g : graphs) gps.push_back(g.get());
    auto offset = makeOffsets(gps);
    int max_layer = 0;
    for (const auto* g : gps) max_layer = std::max(max_layer, g->getMaxLayer());

    HNSW::Config cfg = params_.hnsw_config;
    cfg.M = 16; cfg.M0 = 32;

    auto result = buildEmptyMerged(gps, offset, cfg);

    for (int layer = 0; layer <= max_layer; ++layer)
        mergeSingleLayer(*result, gps, layer, ops);

    return result;
}

void IGTM::mergeSingleLayer(
    HNSW& result,
    const std::vector<const HNSW*>& graphs,
    int layer,
    OperationCounter& ops)
{
    auto offset = makeOffsets(graphs);
    size_t M    = (layer == 0) ? 32u : 16u;

    
    
    for (size_t ai = 0; ai < graphs.size(); ++ai) {
        const HNSW* graph_a = graphs[ai];
        idx_t base_a        = offset[ai];

        
        std::unordered_set<idx_t> not_done;
        for (idx_t i = 0; i < (idx_t)graph_a->size(); ++i)
            if (graph_a->getLevel(i) > layer)
                not_done.insert(i);

        while (!not_done.empty()) {
            
            idx_t curr_local = *not_done.begin();
            const auto& q_start = result.getData(base_a + curr_local);

            
            std::vector<std::vector<idx_t>> P(graphs.size());
            for (size_t oi = 0; oi < graphs.size(); ++oi) {
                if (oi == ai) continue;
                OperationCounter sops;
                auto sr = graphs[oi]->searchKnn(q_start, params_.M, params_.jump_ef, sops);
                ops += sops;
                for (const auto& [d, id] : sr)
                    if (graphs[oi]->getLevel(id) > layer)
                        P[oi].push_back(id);
            }

            
            while (true) {
                if (!not_done.count(curr_local)) break;
                not_done.erase(curr_local);

                idx_t gid = base_a + curr_local;
                const auto& q = result.getData(gid);

                
                std::vector<HNSW::Neighbor> all_cands = originalEdges(graph_a, curr_local, layer, base_a, result, ops);

                
                for (size_t oi = 0; oi < graphs.size(); ++oi) {
                    if (oi == ai || P[oi].empty()) continue;
                    OperationCounter sops;
                    auto sr = graphs[oi]->searchLayerFrom(q, params_.local_ef, layer, P[oi], sops);
                    ops += sops;
                    for (const auto& nb : sr.neighbors)
                        all_cands.push_back({offset[oi] + nb.id, nb.distance});

                    
                    P[oi].clear();
                    size_t take = std::min((size_t)params_.M, sr.neighbors.size());
                    for (size_t j = 0; j < take; ++j)
                        P[oi].push_back(sr.neighbors[j].id);
                }

                
                auto selected = result.selectNeighborsHeuristic(q, all_cands, M);
                result.setNeighbors(gid, layer, selected);

                
                OperationCounter nops;
                std::vector<idx_t> self_ep = {curr_local};
                auto next_sr = graph_a->searchLayerFrom(q, params_.next_step_ef, layer, self_ep, nops);
                ops += nops;

                
                bool found = false;
                size_t checked = 0;
                for (const auto& nb : next_sr.neighbors) {
                    if (checked++ >= (size_t)params_.next_step_k) break;
                    if (not_done.count(nb.id)) {
                        curr_local = nb.id;
                        found = true;
                        break;
                    }
                }
                if (!found) break;
            }
        }
    }
}

std::unique_ptr<HNSW> CGTM::merge(
    const std::vector<std::unique_ptr<HNSW>>& graphs,
    OperationCounter& ops)
{
    if (graphs.empty()) return nullptr;

    std::vector<const HNSW*> gps;
    for (const auto& g : graphs) gps.push_back(g.get());
    auto offset = makeOffsets(gps);
    int max_layer = 0;
    for (const auto* g : gps) max_layer = std::max(max_layer, g->getMaxLayer());

    HNSW::Config cfg = params_.hnsw_config;
    cfg.M = 16; cfg.M0 = 32;

    auto result = buildEmptyMerged(gps, offset, cfg);

    for (int layer = 0; layer <= max_layer; ++layer)
        mergeSingleLayer(*result, gps, layer, ops);

    return result;
}

void CGTM::mergeSingleLayer(
    HNSW& result,
    const std::vector<const HNSW*>& graphs,
    int layer,
    OperationCounter& ops)
{
    auto offset = makeOffsets(graphs);
    size_t M    = (layer == 0) ? 32u : 16u;

    
    std::unordered_set<idx_t> not_done_set;
    std::vector<idx_t> not_done_vec;
    for (size_t gi = 0; gi < graphs.size(); ++gi)
        for (idx_t i = 0; i < (idx_t)graphs[gi]->size(); ++i)
            if (graphs[gi]->getLevel(i) > layer) {
                idx_t gid = offset[gi] + i;
                not_done_set.insert(gid);
                not_done_vec.push_back(gid);
            }

    
    auto findShard = [&](idx_t gid, size_t& gi_out, idx_t& lid_out) {
        for (size_t i = 0; i < graphs.size(); ++i)
            if (gid >= offset[i] && gid < offset[i+1]) {
                gi_out  = i;
                lid_out = gid - offset[i];
                return;
            }
        gi_out = 0; lid_out = 0;
    };

    std::mt19937 gen(42);
    size_t nd_ptr = 0; 

    
    std::vector<std::vector<idx_t>> P(graphs.size());

    while (!not_done_set.empty()) {
        
        while (nd_ptr < not_done_vec.size() && !not_done_set.count(not_done_vec[nd_ptr]))
            ++nd_ptr;
        if (not_done_set.empty()) break;

        
        std::uniform_int_distribution<size_t> dis(0, not_done_set.size() - 1);
        auto it = not_done_set.begin();
        std::advance(it, dis(gen) % not_done_set.size());
        idx_t v_star = *it;

        const auto& q_start = result.getData(v_star);

        
        for (size_t gi = 0; gi < graphs.size(); ++gi) {
            P[gi].clear();
            OperationCounter sops;
            auto sr = graphs[gi]->searchKnn(q_start, params_.M, params_.jump_ef, sops);
            ops += sops;
            for (const auto& [d, id] : sr)
                if (graphs[gi]->getLevel(id) > layer)
                    P[gi].push_back(id);
        }

        idx_t curr_global = v_star;

        while (not_done_set.count(curr_global)) {
            not_done_set.erase(curr_global);

            size_t origin_gi; idx_t origin_lid;
            findShard(curr_global, origin_gi, origin_lid);
            const auto& q = result.getData(curr_global);

            
            std::vector<std::vector<HNSW::Neighbor>> C(graphs.size());
            for (size_t gi = 0; gi < graphs.size(); ++gi) {
                if (P[gi].empty()) continue;
                OperationCounter sops;
                auto sr = graphs[gi]->searchLayerFrom(q, params_.local_ef, layer, P[gi], sops);
                ops += sops;
                C[gi] = sr.neighbors;
            }

            
            std::vector<HNSW::Neighbor> all_cands = originalEdges(
                graphs[origin_gi], origin_lid, layer, offset[origin_gi], result, ops);
            for (size_t gi = 0; gi < graphs.size(); ++gi) {
                if (gi == origin_gi) continue;
                for (const auto& nb : C[gi])
                    all_cands.push_back({offset[gi] + nb.id, nb.distance});
            }

            
            auto selected = result.selectNeighborsHeuristic(q, all_cands, M);
            result.setNeighbors(curr_global, layer, selected);

            
            idx_t best_next = (idx_t)-1;
            dist_t best_d   = std::numeric_limits<dist_t>::max();
            for (size_t gi = 0; gi < graphs.size(); ++gi) {
                size_t cnt = 0;
                for (const auto& nb : C[gi]) {
                    if (cnt++ >= (size_t)params_.next_step_k) break;
                    idx_t gnb = offset[gi] + nb.id;
                    if (not_done_set.count(gnb) && nb.distance < best_d) {
                        best_d    = nb.distance;
                        best_next = gnb;
                    }
                }
            }

            
            for (size_t gi = 0; gi < graphs.size(); ++gi) {
                P[gi].clear();
                size_t take = std::min((size_t)params_.next_step_k, C[gi].size());
                for (size_t j = 0; j < take; ++j) P[gi].push_back(C[gi][j].id);
            }

            if (best_next == (idx_t)-1) break;
            curr_global = best_next;
        }
    }
}

std::unique_ptr<HNSW> SIGM::merge(
    const std::vector<std::unique_ptr<HNSW>>& graphs,
    OperationCounter& ops)
{
    if (graphs.empty()) return nullptr;

    size_t total = 0, dim = graphs[0]->dimension();
    for (const auto& g : graphs) total += g->size();

    HNSW::Config cfg = params_.hnsw_config;
    cfg.M             = 16;
    cfg.M0            = 32;
    cfg.ef_construction = params_.ef_construction;

    auto result = std::make_unique<HNSW>(dim, total, cfg);
    idx_t cur_id = 0;
    for (const auto& g : graphs)
        for (idx_t i = 0; i < (idx_t)g->size(); ++i) {
            OperationCounter iops;
            result->addPoint(g->getData(i), cur_id++, iops);
            ops += iops;
        }
    return result;
}

std::unique_ptr<HNSW> ESM::merge(
    const std::vector<std::unique_ptr<HNSW>>& graphs,
    OperationCounter& ops)
{
    if (graphs.empty()) return nullptr;

    std::vector<const HNSW*> gps;
    for (const auto& g : graphs) gps.push_back(g.get());
    auto offset = makeOffsets(gps);
    int max_layer = 0;
    for (const auto* g : gps) max_layer = std::max(max_layer, g->getMaxLayer());

    HNSW::Config cfg = params_.hnsw_config;
    cfg.M = 16; cfg.M0 = 32;

    auto result = buildEmptyMerged(gps, offset, cfg);

    for (int layer = 0; layer <= max_layer; ++layer)
        mergeSingleLayer(*result, gps, layer, ops);

    return result;
}

void ESM::mergeSingleLayer(
    HNSW& result,
    const std::vector<const HNSW*>& graphs,
    int layer,
    OperationCounter& ops)
{
    auto offset = makeOffsets(graphs);
    size_t M    = (layer == 0) ? 32u : 16u;
    size_t ef   = std::max(params_.join_frac, M);

    for (size_t ai = 0; ai < graphs.size(); ++ai) {
        const HNSW* g = graphs[ai];
        idx_t base    = offset[ai];

        std::unordered_set<idx_t> not_done;
        for (idx_t i = 0; i < (idx_t)g->size(); ++i)
            if (g->getLevel(i) > layer)
                not_done.insert(i);

        while (!not_done.empty()) {
            idx_t curr_local = *not_done.begin();
            const auto& q_start = result.getData(base + curr_local);

            
            std::vector<std::vector<idx_t>> P(graphs.size());
            for (size_t oi = 0; oi < graphs.size(); ++oi) {
                if (oi == ai) continue;
                OperationCounter sops;
                auto sr = graphs[oi]->searchKnn(q_start, ef, ef, sops);
                ops += sops;
                for (const auto& [d, id] : sr)
                    if (graphs[oi]->getLevel(id) > layer)
                        P[oi].push_back(id);
            }

            while (not_done.count(curr_local)) {
                not_done.erase(curr_local);
                idx_t gid = base + curr_local;
                const auto& q = result.getData(gid);

                std::vector<HNSW::Neighbor> cands = originalEdges(g, curr_local, layer, base, result, ops);

                for (size_t oi = 0; oi < graphs.size(); ++oi) {
                    if (oi == ai || P[oi].empty()) continue;
                    OperationCounter sops;
                    auto sr = graphs[oi]->searchLayerFrom(q, ef, layer, P[oi], sops);
                    ops += sops;
                    for (const auto& nb : sr.neighbors)
                        cands.push_back({offset[oi] + nb.id, nb.distance});
                    P[oi].clear();
                    size_t take = std::min(ef, sr.neighbors.size());
                    for (size_t j = 0; j < take; ++j) P[oi].push_back(sr.neighbors[j].id);
                }

                auto selected = result.selectNeighborsHeuristic(q, cands, M);
                result.setNeighbors(gid, layer, selected);

                
                idx_t next_local = (idx_t)-1;
                for (idx_t nb : g->getNeighbors(curr_local, layer)) {
                    if (not_done.count(nb)) { next_local = nb; break; }
                }
                if (next_local != (idx_t)-1) {
                    curr_local = next_local;
                } else {
                    OperationCounter nops;
                    auto sr = g->searchLayerFrom(q, ef, layer, {curr_local}, nops);
                    ops += nops;
                    bool found = false;
                    for (const auto& nb : sr.neighbors) {
                        if (not_done.count(nb.id)) { curr_local = nb.id; found = true; break; }
                    }
                    if (!found) break;
                }
            }
        }
    }
}

HierarchicalMergingApp::HierarchicalMergingApp(
    std::unique_ptr<MergeAlgorithm> algo,
    const AppParams& params)
    : merge_algo_(std::move(algo))
    , params_(params) {}

std::unique_ptr<HNSW> HierarchicalMergingApp::run(
    const std::vector<std::vector<float>>& data,
    OperationCounter& ops)
{
    size_t ns   = params_.num_shards;
    size_t n    = data.size();
    size_t shard_sz = (n + ns - 1) / ns;

    std::vector<std::unique_ptr<HNSW>> shards(ns);
    for (size_t si = 0; si < ns; ++si) {
        size_t s = si * shard_sz, e = std::min(s + shard_sz, n);
        shards[si] = std::make_unique<HNSW>(data[0].size(), e - s, params_.hnsw_config);
        for (size_t i = s; i < e; ++i) {
            OperationCounter iops;
            shards[si]->addPoint(data[i], (idx_t)(i - s), iops);
            ops += iops;
        }
    }

    while (shards.size() > 1) {
        std::vector<std::unique_ptr<HNSW>> next;
        for (size_t i = 0; i + 1 < shards.size(); i += 2) {
            std::vector<std::unique_ptr<HNSW>> pair;
            pair.push_back(std::move(shards[i]));
            pair.push_back(std::move(shards[i+1]));
            OperationCounter mops;
            next.push_back(merge_algo_->merge(pair, mops));
            ops += mops;
        }
        if (shards.size() % 2 == 1) next.push_back(std::move(shards.back()));
        shards = std::move(next);
    }
    return std::move(shards[0]);
}

std::unique_ptr<HNSW> DivideAndConquerBuilder::build(
    const std::vector<std::vector<float>>& data,
    OperationCounter& ops)
{
    size_t n  = data.size();
    size_t ns = (n + params_.shard_size - 1) / params_.shard_size;
    std::cout << "Building " << ns << " shards of ~" << params_.shard_size << " pts\n";

    std::vector<std::unique_ptr<HNSW>> shards(ns);
    std::vector<OperationCounter> shard_ops(ns);

    #pragma omp parallel for num_threads(params_.num_threads) schedule(dynamic)
    for (size_t si = 0; si < ns; ++si) {
        size_t s = si * params_.shard_size, e = std::min(s + params_.shard_size, n);
        shards[si] = std::make_unique<HNSW>(data[0].size(), e - s, params_.hnsw_config);
        for (size_t i = s; i < e; ++i) {
            OperationCounter iops;
            shards[si]->addPoint(data[i], (idx_t)(i - s), iops);
            shard_ops[si] += iops;
        }
        #pragma omp critical
        std::cout << "  Shard " << si << ": " << (e-s) << " pts\n";
    }
    for (auto& so : shard_ops) ops += so;

    while (shards.size() > 1) {
        size_t np = shards.size() / 2;
        std::vector<std::unique_ptr<HNSW>> next(np + shards.size() % 2);
        std::vector<OperationCounter> mops(np);

        #pragma omp parallel for num_threads(params_.num_threads) schedule(dynamic)
        for (size_t i = 0; i < np; ++i) {
            std::vector<std::unique_ptr<HNSW>> pair;
            pair.push_back(std::move(shards[i*2]));
            pair.push_back(std::move(shards[i*2+1]));
            next[i] = merge_algo_->merge(pair, mops[i]);
        }
        if (shards.size() % 2) next[np] = std::move(shards.back());
        for (auto& mo : mops) ops += mo;
        shards = std::move(next);
    }
    return std::move(shards[0]);
}
