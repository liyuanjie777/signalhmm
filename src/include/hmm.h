#pragma once
#include "model.h"
#include "variable.h"
#include "sparsetransition.h"

class HMM {
public:
    HMM(const std::vector<EmissionModel*>& emit, SparseTransition* transit, std::vector<Real>& prob_pi);
    void EM_step(const std::vector<std::vector<Real>>& datas, const int data_dim, const char* method, const std::vector<std::vector<std::vector<int>>>& adj_lists);
    void EM_step_ref(const std::vector<std::vector<Real>>& datas, const std::vector<std::vector<int>>& refs, const int data_dim, const char* method, const std::vector<std::vector<std::vector<int>>>& adj_lists);
    void infer(const std::vector<std::vector<Real>>& datas, std::vector<std::vector<int>>& labels, const int data_dim, const int beam_width) const;
    Real update(const char* method);

private:
    Real viterbi(const Real* data, int* label, const int n, const int m, const int beam_width) const;
    int iter_ = 0;
    float residual_ = 0;
    // external variables
    std::vector<EmissionModel*> emit_;
    SparseTransition* transit_;
    std::vector<Real>& pi_;
    // cache, temporary, or internal variables
    std::vector<Real> pi_cache_;
    std::vector<std::vector<int>> shared_emit_;
};
