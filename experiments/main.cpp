#include "hnsw.hpp"
#include "merge_algorithms.hpp"
#include "dataset.hpp"
#include "metrics.hpp"
#include "graph_io.hpp"
#include <iostream>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <omp.h>

using json = nlohmann::json;
namespace fs = std::filesystem;


static json defaultConfig() {
    return json::parse(R"({
  "dataset": "siftsmall",
  "data_dir": "data",
  "results_dir": "results",
  "graphs_dir": "graphs",
  "save_graphs": true,
  "load_graphs": true,
  "num_threads": 4,
  "hnsw": {
    "M": 16,
    "M0": 32,
    "ef_construction": 200,
    "use_heuristic": true
  },
  "search": {
    "k": 5,
    "ef_values": [32, 40, 50, 64, 72]
  },
  "experiments": [
    {
      "num_shards": 2,
      "algorithms": [
        {"name": "NGM",  "params": {"jump_ef": 20}},
        {"name": "SIGM", "params": {"ef_construction": 32}},
        {"name": "ESM",  "params": {"join_frac": 20}},
        {"name": "IGTM", "params": {"jump_ef": 20, "local_ef": 5, "next_step_k": 3, "next_step_ef": 3, "M": 1}},
        {"name": "IGTM", "params": {"jump_ef": 64, "local_ef": 5, "next_step_k": 3, "next_step_ef": 3, "M": 3}},
        {"name": "CGTM", "params": {"jump_ef": 20, "local_ef": 5, "next_step_k": 3, "next_step_ef": 3, "M": 1}},
        {"name": "CGTM", "params": {"jump_ef": 64, "local_ef": 5, "next_step_k": 3, "next_step_ef": 3, "M": 3}}
      ]
    },
    {
      "num_shards": 4,
      "algorithms": [
        {"name": "NGM",  "params": {"jump_ef": 20}},
        {"name": "SIGM", "params": {"ef_construction": 32}},
        {"name": "ESM",  "params": {"join_frac": 20}},
        {"name": "IGTM", "params": {"jump_ef": 64, "local_ef": 5, "next_step_k": 3, "next_step_ef": 3, "M": 1}},
        {"name": "IGTM", "params": {"jump_ef": 64, "local_ef": 10, "next_step_k": 3, "next_step_ef": 3, "M": 3}},
        {"name": "CGTM", "params": {"jump_ef": 64, "local_ef": 5, "next_step_k": 3, "next_step_ef": 3, "M": 3}},
        {"name": "CGTM", "params": {"jump_ef": 64, "local_ef": 10, "next_step_k": 3, "next_step_ef": 3, "M": 3}}
      ]
    }
  ]
})");
}


using Clock = std::chrono::high_resolution_clock;
static long long ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
}


static HNSW::Config hnswConfigFromJson(const json& j) {
    HNSW::Config cfg;
    cfg.M               = j.value("M",               16);
    cfg.M0              = j.value("M0",              32);
    cfg.ef_construction = j.value("ef_construction", 200);
    cfg.use_heuristic   = j.value("use_heuristic",   true);
    cfg.ml              = 1.0 / std::log((double)cfg.M);
    return cfg;
}


struct ShardSnap {
    std::vector<std::vector<float>>              data;
    std::vector<int>                             levels;
    std::vector<std::vector<std::vector<idx_t>>> neighbors;
    idx_t entry_point;
    int   max_layer;
    size_t size() const { return data.size(); }
};

static ShardSnap captureSnap(const HNSW& g) {
    ShardSnap s;
    s.entry_point = g.getEntryPoint();
    s.max_layer   = g.getMaxLayer();
    size_t n      = g.size();
    s.data.resize(n);
    s.levels.resize(n);
    s.neighbors.resize(n);
    for (idx_t i = 0; i < (idx_t)n; ++i) {
        s.data[i]   = g.getData(i);
        s.levels[i] = g.getLevel(i);
        s.neighbors[i].resize(g.getLevel(i));
        for (int l = 0; l < g.getLevel(i); ++l)
            s.neighbors[i][l] = g.getNeighbors(i, l);
    }
    return s;
}

static std::unique_ptr<HNSW> restoreSnap(const ShardSnap& s, const HNSW::Config& cfg) {
    auto g = std::make_unique<HNSW>(s.data[0].size(), s.data.size(), cfg);
    for (idx_t i = 0; i < (idx_t)s.data.size(); ++i)
        g->addPointWithLevel(s.data[i], i, s.levels[i]);
    for (idx_t i = 0; i < (idx_t)s.data.size(); ++i)
        for (int l = 0; l < s.levels[i]; ++l)
            g->setNeighbors(i, l, s.neighbors[i][l]);
    return g;
}


static std::unique_ptr<MergeAlgorithm> makeAlgo(const std::string& name, const json& params) {
    if (name == "NGM") {
        NGMParams p;
        p.jump_ef = params.value("jump_ef", 20);
        return std::make_unique<NGM>(p);
    }
    if (name == "SIGM") {
        SIGMParams p;
        p.ef_construction = params.value("ef_construction", 32);
        return std::make_unique<SIGM>(p);
    }
    if (name == "ESM") {
        ESMParams p;
        p.join_frac = params.value("join_frac", 20);
        return std::make_unique<ESM>(p);
    }
    if (name == "IGTM") {
        IGTMParams p;
        p.jump_ef      = params.value("jump_ef",      64);
        p.local_ef     = params.value("local_ef",      5);
        p.next_step_k  = params.value("next_step_k",   3);
        p.next_step_ef = params.value("next_step_ef",  3);
        p.M            = params.value("M",             1);
        return std::make_unique<IGTM>(p);
    }
    if (name == "CGTM") {
        CGTMParams p;
        p.jump_ef      = params.value("jump_ef",      64);
        p.local_ef     = params.value("local_ef",      5);
        p.next_step_k  = params.value("next_step_k",   3);
        p.next_step_ef = params.value("next_step_ef",  3);
        p.M            = params.value("M",             1);
        return std::make_unique<CGTM>(p);
    }
    throw std::runtime_error("Unknown algorithm: " + name);
}


struct EvalResult { double recall; double avg_dist; long long ms; };

static EvalResult evalSearch(
    HNSW& h,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<uint32_t>>& gt,
    size_t k, size_t ef)
{
    OperationCounter ops;
    std::vector<std::vector<uint32_t>> results;
    results.reserve(queries.size());
    auto t0 = Clock::now();
    for (const auto& q : queries) {
        OperationCounter so;
        auto sr = h.searchKnn(q, k, ef, so);
        ops += so;
        std::vector<uint32_t> ids;
        for (auto& [d, id] : sr) ids.push_back(id);
        results.push_back(std::move(ids));
    }
    long long elapsed = ms_since(t0);
    double recall   = Metrics::computeRecall(gt, results, k);
    double avg_dist = (double)ops.distance_computations.load() / (double)queries.size();
    return {recall, avg_dist, elapsed};
}


static std::unique_ptr<HNSW> parallelHierarchicalMerge(
    std::vector<std::unique_ptr<HNSW>> shards,
    const std::function<std::unique_ptr<MergeAlgorithm>()>& factory,
    OperationCounter& ops,
    int num_threads)
{
    while (shards.size() > 1) {
        size_t np     = shards.size() / 2;
        bool has_odd  = (shards.size() % 2 == 1);

        std::vector<std::unique_ptr<HNSW>> next(np + (has_odd ? 1 : 0));
        std::vector<OperationCounter>       mops(np);

        #pragma omp parallel for num_threads(num_threads) schedule(dynamic)
        for (int i = 0; i < (int)np; ++i) {
            std::vector<std::unique_ptr<HNSW>> pair;
            pair.push_back(std::move(shards[i * 2]));
            pair.push_back(std::move(shards[i * 2 + 1]));
            next[i] = factory()->merge(pair, mops[i]);
        }
        if (has_odd) next[np] = std::move(shards.back());

        for (auto& mo : mops) ops += mo;
        shards = std::move(next);
    }
    return std::move(shards[0]);
}


static std::vector<ShardSnap> buildShards(
    const std::vector<std::vector<float>>& base,
    size_t ns,
    const HNSW::Config& cfg,
    int num_threads,
    long long& build_ms_out,
    OperationCounter& build_ops_out)
{
    size_t shard_sz = (base.size() + ns - 1) / ns;
    std::vector<ShardSnap>      snaps(ns);
    std::vector<OperationCounter> shard_ops(ns);
    auto t0 = Clock::now();

    #pragma omp parallel for num_threads(num_threads) schedule(dynamic)
    for (int si = 0; si < (int)ns; ++si) {
        size_t s = (size_t)si * shard_sz;
        size_t e = std::min(s + shard_sz, base.size());
        HNSW g(base[0].size(), e - s, cfg);
        for (size_t i = s; i < e; ++i) {
            OperationCounter iops;
            g.addPoint(base[i], (idx_t)(i - s), iops);
            shard_ops[si] += iops;
        }
        snaps[si] = captureSnap(g);
        #pragma omp critical
        std::cout << "  shard " << si << ": " << (e - s)
                  << " pts  max_layer=" << g.getMaxLayer()
                  << "  dist_ops=" << shard_ops[si].distance_computations.load() << "\n";
    }
    build_ms_out = ms_since(t0);
    for (auto& so : shard_ops) build_ops_out += so;
    return snaps;
}


int main(int argc, char** argv) {
    std::string config_path;
    std::string dataset_override;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else {
            dataset_override = arg;
        }
    }

    json cfg = defaultConfig();
    if (!config_path.empty()) {
        std::ifstream f(config_path);
        if (!f) { std::cerr << "Cannot open config: " << config_path << "\n"; return 1; }
        json user_cfg;
        f >> user_cfg;
        cfg.merge_patch(user_cfg);
        std::cout << "Loaded config: " << config_path << "\n";
    }
    if (!dataset_override.empty()) cfg["dataset"] = dataset_override;

    std::string dataset     = cfg["dataset"];
    std::string data_dir    = cfg["data_dir"];
    std::string results_dir = cfg["results_dir"];
    std::string graphs_dir  = cfg["graphs_dir"];
    bool save_graphs        = cfg.value("save_graphs", true);
    bool load_graphs        = cfg.value("load_graphs", true);
    int  num_threads        = cfg.value("num_threads", 4);
    omp_set_num_threads(num_threads);

    HNSW::Config hnsw_cfg = hnswConfigFromJson(cfg["hnsw"]);
    size_t K              = cfg["search"].value("k", 5);
    std::vector<size_t> ef_vals = cfg["search"]["ef_values"].get<std::vector<size_t>>();

    std::string base_f, query_f, gt_f;
    if (dataset == "siftsmall") {
        base_f  = data_dir + "/siftsmall/siftsmall_base.fvecs";
        query_f = data_dir + "/siftsmall/siftsmall_query.fvecs";
        gt_f    = data_dir + "/siftsmall/siftsmall_groundtruth.ivecs";
    } else if (dataset == "sift1m") {
        base_f  = data_dir + "/sift1m/sift_base.fvecs";
        query_f = data_dir + "/sift1m/sift_query.fvecs";
        gt_f    = data_dir + "/sift1m/sift_groundtruth.ivecs";
    } else {
        std::cerr << "Unknown dataset: " << dataset << "\n"; return 1;
    }

    std::cout << "Loading dataset: " << dataset << "\n";
    auto base = Dataset::loadFvecs(base_f);
    auto quer = Dataset::loadFvecs(query_f);
    auto gt   = Dataset::loadIvecs(gt_f);
    std::cout << "  base=" << base.size() << "  queries=" << quer.size()
              << "  dim=" << base[0].size() << "\n\n";

    fs::create_directories(results_dir);
    fs::create_directories(graphs_dir);

    json all_results = json::array();

    std::cout << "=== Baseline: standard sequential build ===\n";
    {
        std::string baseline_path = graphs_dir + "/baseline_" + dataset + ".bin";
        std::unique_ptr<HNSW> h;
        long long build_ms = 0;

        if (load_graphs && fs::exists(baseline_path)) {
            std::cout << "  Loading baseline graph from: " << baseline_path << "\n";
            auto t0 = Clock::now();
            h = GraphIO::load(baseline_path);
            build_ms = ms_since(t0);
            std::cout << "  Loaded in " << build_ms << "ms\n";
        } else {
            auto t0 = Clock::now();
            h = std::make_unique<HNSW>(base[0].size(), base.size(), hnsw_cfg);
            for (size_t i = 0; i < base.size(); ++i) {
                if ((i + 1) % 10000 == 0)
                    std::cout << "  " << (i + 1) << "/" << base.size() << "\r" << std::flush;
                h->addPoint(base[i], (idx_t)i);
            }
            build_ms = ms_since(t0);
            std::cout << "\n  build=" << build_ms << "ms"
                      << "  dist_ops=" << h->getOperations().distance_computations.load() << "\n";
            if (save_graphs) {
                std::cout << "  Saving baseline graph to: " << baseline_path << "\n";
                GraphIO::save(*h, baseline_path);
            }
        }

        json entry;
        entry["method"]         = "standard";
        entry["build_ms"]       = build_ms;
        entry["build_dist_ops"] = h->getOperations().distance_computations.load();
        json search_arr = json::array();
        for (size_t ef : ef_vals) {
            auto r = evalSearch(*h, quer, gt, K, ef);
            std::cout << "    ef=" << ef << "  recall=" << r.recall
                      << "  avg_dist=" << (long long)r.avg_dist << "\n";
            json sr; sr["ef"]=ef; sr["recall"]=r.recall; sr["avg_dist"]=r.avg_dist; sr["ms"]=r.ms;
            search_arr.push_back(sr);
        }
        entry["search"] = search_arr;
        all_results.push_back(entry);
    }

    for (const auto& exp : cfg["experiments"]) {
        size_t ns = exp["num_shards"].get<size_t>();
        std::cout << "\n=== " << ns << " shards ===\n";

        // Load or build shards
        std::vector<ShardSnap> snaps;
        long long shard_build_ms  = 0;
        size_t    shard_dist_ops  = 0; // total distance computations across all shards

        bool all_shards_exist = load_graphs;
        if (load_graphs) {
            for (size_t si = 0; si < ns; ++si) {
                std::string sp = graphs_dir + "/shard_" + dataset
                               + "_n" + std::to_string(ns)
                               + "_s" + std::to_string(si) + ".bin";
                if (!fs::exists(sp)) { all_shards_exist = false; break; }
            }
        } else {
            all_shards_exist = false;
        }

        if (all_shards_exist) {
            std::cout << "  Loading " << ns << " shards from disk...\n";
            auto t0 = Clock::now();
            snaps.resize(ns);
            for (size_t si = 0; si < ns; ++si) {
                std::string sp = graphs_dir + "/shard_" + dataset
                               + "_n" + std::to_string(ns)
                               + "_s" + std::to_string(si) + ".bin";
                auto g = GraphIO::load(sp);
                snaps[si] = captureSnap(*g);
                std::cout << "  shard " << si << ": " << snaps[si].size()
                          << " pts  max_layer=" << snaps[si].max_layer << "\n";
            }
            shard_build_ms = ms_since(t0);
            std::cout << "  Loaded in " << shard_build_ms << "ms\n";
        } else {
            std::cout << "  Building " << ns << " shards (threads=" << num_threads << ")...\n";
            OperationCounter shard_ops_counter;
            snaps = buildShards(base, ns, hnsw_cfg, num_threads, shard_build_ms, shard_ops_counter);
            shard_dist_ops = shard_ops_counter.distance_computations.load();
            std::cout << "  shard build: " << shard_build_ms << "ms"
                      << "  total_dist_ops=" << shard_dist_ops << "\n";
            if (save_graphs) {
                for (size_t si = 0; si < ns; ++si) {
                    std::string sp = graphs_dir + "/shard_" + dataset
                                   + "_n" + std::to_string(ns)
                                   + "_s" + std::to_string(si) + ".bin";
                    auto g = restoreSnap(snaps[si], hnsw_cfg);
                    GraphIO::save(*g, sp);
                    std::cout << "  Saved shard " << si << " -> " << sp << "\n";
                }
            }
        }

        for (const auto& algo_spec : exp["algorithms"]) {
            std::string algo_name   = algo_spec["name"];
            json        algo_params = algo_spec.value("params", json::object());

            std::cout << "\n--- " << algo_name << "  shards=" << ns
                      << "  " << algo_params.dump() << "\n";

            std::vector<std::unique_ptr<HNSW>> shards;
            shards.reserve(ns);
            for (const auto& snap : snaps)
                shards.push_back(restoreSnap(snap, hnsw_cfg));

            auto factory = [&]() -> std::unique_ptr<MergeAlgorithm> {
                return makeAlgo(algo_name, algo_params);
            };

            OperationCounter mops;
            auto t0 = Clock::now();
            auto h = parallelHierarchicalMerge(std::move(shards), factory, mops, num_threads);
            long long merge_ms = ms_since(t0);

            std::cout << "  merge=" << merge_ms << "ms"
                      << "  merge_dist_ops=" << mops.distance_computations.load()
                      << "  max_layer=" << h->getMaxLayer() << "\n";

            if (save_graphs) {
                std::string out_name = graphs_dir + "/merged_" + algo_name
                                     + "_shards" + std::to_string(ns)
                                     + "_" + dataset + ".bin";
                GraphIO::save(*h, out_name);
                std::cout << "  Saved merged -> " << out_name << "\n";
            }

            json entry;
            entry["method"]          = algo_name;
            entry["params"]          = algo_params;
            entry["num_shards"]      = ns;
            entry["shard_build_ms"]  = shard_build_ms;
            entry["shard_dist_ops"]  = shard_dist_ops;
            entry["merge_ms"]        = merge_ms;
            entry["total_ms"]        = shard_build_ms + merge_ms;
            entry["merge_dist_ops"]  = mops.distance_computations.load();
            entry["total_dist_ops"]  = shard_dist_ops + mops.distance_computations.load();

            json search_arr = json::array();
            for (size_t ef : ef_vals) {
                auto r = evalSearch(*h, quer, gt, K, ef);
                std::cout << "    ef=" << ef << "  recall=" << r.recall
                          << "  avg_dist=" << (long long)r.avg_dist << "\n";
                json sr; sr["ef"]=ef; sr["recall"]=r.recall; sr["avg_dist"]=r.avg_dist; sr["ms"]=r.ms;
                search_arr.push_back(sr);
            }
            entry["search"] = search_arr;
            all_results.push_back(entry);

            std::string fname = results_dir + "/" + algo_name
                              + "_shards" + std::to_string(ns)
                              + "_" + dataset + ".json";
            std::ofstream fout(fname);
            fout << std::setw(2) << entry << "\n";
            std::cout << "  Saved: " << fname << "\n";
        }
    }

    std::string agg_path = results_dir + "/all_" + dataset + ".json";
    std::ofstream agg_out(agg_path);
    agg_out << std::setw(2) << all_results << "\n";
    std::cout << "\n=== Done. Results in " << agg_path << " ===\n";
    return 0;
}
