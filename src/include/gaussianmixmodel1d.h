#pragma once
#include "model.h"

class GaussianMixModel1D : public EmissionModel {
public:
    explicit GaussianMixModel1D(int n_components, bool frozen);
    void emission(const Real* obs, Real* probs, int num) const override;
    void score(const Real* obs, Real* probs, int num) const override;
    void accumulate(const Real* x, const Real* gamma, int n) override;
    void update() override;
    static void update(GaussianMixModel1D** em, int size);
    void setValues(const Real* values, int n) override;
    std::vector<Real> save() override;
    void reset();
    Real coverage() override;
    void disable(const Real cov) override;
    void setCoverage(const Real coverage) override;

private:
    void refresh();
    void loglikelihood(Real x, Real* probs) const;
    int n_components_;
    bool frozen_;
    bool disable_;
    Real coverage_;
    std::vector<Real> means_, vars_, log_weights_;
    std::vector<Real> inv_std_, constants_;
    std::vector<Real> sum_k_gamma_, sum_k_x_, sum_k_xx_;
};
