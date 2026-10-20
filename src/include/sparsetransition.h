#pragma once
#include "model.h"
#include "mymath.hpp"

class SparseTransition
{
public:
    SparseTransition() = default;
    ~SparseTransition() = default;
    SparseTransition(const SparseTransition&) = default;
    SparseTransition& operator=(const SparseTransition&) = default;
    SparseTransition(SparseTransition&&) noexcept = default;
    SparseTransition& operator=(SparseTransition&&) noexcept = default;

    void save(int* x, int* y, Real* val) const;
    void fill(const int* x, const int* y, const Real* val, const int num, const int dim);

    Real transition(const int i, const int j) const;
    SparseVectorView get_row(const int i);
    SparseVectorView get_col(const int j);
    void mulMV(const SparseVectorView& idata, Real* odata) const;
    void mulVM(const SparseVectorView& idata, Real* odata) const;
    int num_states() const { return dim_; };
    int num_values() const { return num_; };
    void expectation(const SparseVectorView& alpha, const SparseVectorView& beta, Real* odata) const;
    void accumulate(const Real* idata, const int n);
    void update();
    void ref(const AdjList<int> &ref, const std::vector<int>& parent_id, SparseTransition& out, std::vector<int>& parent_edge) const;
    void accumulate_ref(const SparseTransition* other, const std::vector<int>& parent_edge);

private:
    void normalize();
    std::vector<Real> val_csr;
    std::vector<Real> val_csc;
    std::vector<int> indices_csr;
    std::vector<int> indices_csc;
    std::vector<int> ptr_csr;
    std::vector<int> ptr_csc;
    std::vector<int> csr_csc_map;
    int dim_;
    int num_;
    std::vector<Real> cache_;
};

class InitialState {
    public:
    InitialState() = default;
    explicit InitialState(const std::vector<Real>& x): prob(x), cache_(x) {
        log_normalize(prob.data(), prob.size());
        std::fill(cache_.begin(), cache_.end(), NEGINF);
    }
    void accumulate(const SparseVectorView& vec);
    void accumulate_ref(const InitialState* other, const std::vector<int>& parent_edge);
    void update() {
        log_normalize(cache_.data(), cache_.size());
        prob = cache_;
        std::fill(cache_.begin(), cache_.end(), NEGINF);
    };
    ~InitialState() = default;
    std::vector<Real> prob;
private:
    std::vector<Real> cache_;

};