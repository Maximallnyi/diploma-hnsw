#pragma once
#include "hnsw.hpp"
#include <memory>
#include <string>

class MergeAlgorithm {
public:
    virtual ~MergeAlgorithm() = default;
    virtual std::unique_ptr<HNSW> merge(
        const std::vector<std::unique_ptr<HNSW>>& graphs,
        OperationCounter& ops) = 0;
    virtual std::string name() const = 0;
};

struct NGMParams {
    size_t jump_ef = 20;
    HNSW::Config hnsw_config;
};
class NGM : public MergeAlgorithm {
public:
    using Params = NGMParams;
    explicit NGM(const Params& p = Params()) : params_(p) {}
    std::unique_ptr<HNSW> merge(const std::vector<std::unique_ptr<HNSW>>& g, OperationCounter& ops) override;
    std::string name() const override { return "NGM"; }
private:
    Params params_;
    void mergeSingleLayer(HNSW& result, const std::vector<const HNSW*>& graphs, int layer, OperationCounter& ops);
};

struct IGTMParams {
    size_t jump_ef      = 64;
    size_t local_ef     = 5;
    size_t next_step_k  = 3;
    size_t next_step_ef = 3;
    size_t M            = 1;
    HNSW::Config hnsw_config;
};
class IGTM : public MergeAlgorithm {
public:
    using Params = IGTMParams;
    explicit IGTM(const Params& p = Params()) : params_(p) {}
    std::unique_ptr<HNSW> merge(const std::vector<std::unique_ptr<HNSW>>& g, OperationCounter& ops) override;
    std::string name() const override { return "IGTM"; }
private:
    Params params_;
    void mergeSingleLayer(HNSW& result, const std::vector<const HNSW*>& graphs, int layer, OperationCounter& ops);
};

struct CGTMParams {
    size_t jump_ef      = 64;
    size_t local_ef     = 5;
    size_t next_step_k  = 3;
    size_t next_step_ef = 3;
    size_t M            = 1;
    HNSW::Config hnsw_config;
};
class CGTM : public MergeAlgorithm {
public:
    using Params = CGTMParams;
    explicit CGTM(const Params& p = Params()) : params_(p) {}
    std::unique_ptr<HNSW> merge(const std::vector<std::unique_ptr<HNSW>>& g, OperationCounter& ops) override;
    std::string name() const override { return "CGTM"; }
private:
    Params params_;
    void mergeSingleLayer(HNSW& result, const std::vector<const HNSW*>& graphs, int layer, OperationCounter& ops);
};

struct SIGMParams {
    size_t ef_construction = 32;
    HNSW::Config hnsw_config;
};
class SIGM : public MergeAlgorithm {
public:
    using Params = SIGMParams;
    explicit SIGM(const Params& p = Params()) : params_(p) {}
    std::unique_ptr<HNSW> merge(const std::vector<std::unique_ptr<HNSW>>& g, OperationCounter& ops) override;
    std::string name() const override { return "SIGM"; }
private:
    Params params_;
};

struct ESMParams {
    size_t join_frac = 20;
    HNSW::Config hnsw_config;
};
class ESM : public MergeAlgorithm {
public:
    using Params = ESMParams;
    explicit ESM(const Params& p = Params()) : params_(p) {}
    std::unique_ptr<HNSW> merge(const std::vector<std::unique_ptr<HNSW>>& g, OperationCounter& ops) override;
    std::string name() const override { return "ESM"; }
private:
    Params params_;
    void mergeSingleLayer(HNSW& result, const std::vector<const HNSW*>& graphs, int layer, OperationCounter& ops);
};

struct AppParams {
    size_t num_shards = 4;
    HNSW::Config hnsw_config;
};
class HierarchicalMergingApp {
public:
    HierarchicalMergingApp(std::unique_ptr<MergeAlgorithm> algo, const AppParams& params);
    std::unique_ptr<HNSW> run(const std::vector<std::vector<float>>& data, OperationCounter& ops);
private:
    std::unique_ptr<MergeAlgorithm> merge_algo_;
    AppParams params_;
};

struct DivideAndConquerParams {
    size_t shard_size  = 50000;
    size_t num_threads = 8;
    HNSW::Config hnsw_config;
};
class DivideAndConquerBuilder {
public:
    using Params = DivideAndConquerParams;
    DivideAndConquerBuilder(std::unique_ptr<MergeAlgorithm> algo, const Params& p = Params())
        : merge_algo_(std::move(algo)), params_(p) {}
    std::unique_ptr<HNSW> build(const std::vector<std::vector<float>>& data, OperationCounter& ops);
private:
    std::unique_ptr<MergeAlgorithm> merge_algo_;
    Params params_;
};
