#pragma once
#include "model.h"

class SparseTransition
{
public:
    SparseTransition() = default;
    ~SparseTransition() = default;
    SparseTransition(const SparseTransition&) = default;
    SparseTransition& operator=(const SparseTransition&) = default;
    SparseTransition(SparseTransition&&) noexcept = default;
    SparseTransition& operator=(SparseTransition&&) noexcept = default;

    void save(int* x, int* y, Real* val);
    void fill(const int* x, const int* y, const Real* val, const int num, const int dim);

    Real transition(const int i, const int j) const;
    SparseVectorView get_row(const int i);
    SparseVectorView get_col(const int j);
    void mulMV(const SparseVectorView& idata, Real* odata) const;
    void mulVM(const SparseVectorView& idata, Real* odata) const;
    int num_states() const { return dim_; };
    int num_values() const { return num_; };
    void epsilon_E_step(const SparseVectorView& alpha, const SparseVectorView& beta, Real* odata) const;
    void epsilon_M_step(const Real* idata, const int n);
    void update();
    void ref(const std::vector<int> &ref, SparseTransition& out) const;
    void merge(const SparseTransition& other);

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
    std::vector<int> parent_edge;
};