#pragma once
#include "hmmmodel.h"
#include "model.h"
#include "sparsetransition.h"
#include "variable.h"

class HMM {
public:
    HMM() = default;
    explicit HMM(HMMModel &hmm_model) { _hmm_model = &hmm_model; };
    HMM &operator=(const HMM &) = default;
    void EM_step(std::vector<HMMModel> &hmmmodel, const std::vector<std::vector<Real>> &datas, const int data_dim,
                 const HMMMethod &method, const std::vector<AdjList<int>> &adj_lists);
    void infer(const std::vector<std::vector<Real>> &datas, const int data_dim, std::vector<std::vector<int>> &labels,
               const int beam_width);
    void infer(std::vector<HMMModel> &hmmmodel, const std::vector<std::vector<Real>> &datas, const int data_dim, std::vector<std::vector<int>> &labels,
               const std::vector<AdjList<int>> &bands);
    std::vector<Real> likelihood(std::vector<HMMModel> &hmmmodel, const std::vector<std::vector<Real>> &datas,
                                 const int data_dim, const HMMMethod &method,
                                 const std::vector<AdjList<int>> &adj_lists);
    Real update(const HMMMethod &method);

private:
    Real beam_search(const Real *data, int *label, const int n, const int m, const int beam_width);
    Real viterbi(HMMModel* hmmmodel, const Real *data, int *label, int n, int m, const AdjList<int> &band);
    int iter_ = 0;
    float residual_ = 0;
    // external variables
    HMMModel *_hmm_model = nullptr;
};
