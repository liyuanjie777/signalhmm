#include "gaussianmixmodel1d.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include "mymath.hpp"

GaussianMixModel1D::GaussianMixModel1D(int n_components, bool frozen) :
    n_components_(n_components), frozen_(frozen), coverage_(0.0), disable_(false) {
    if (n_components <= 0) {
        throw std::invalid_argument("GMM1D: component count must be positive");
    }
    means_.assign(n_components, 0.0);
    vars_.resize(n_components);
    std::mt19937 gen(42);
    std::uniform_real_distribution<Real> variance(0.14, 0.15);
    for (Real &v: vars_)
        v = variance(gen);
    log_weights_.assign(n_components, -std::log(static_cast<Real>(n_components)));
    inv_std_.resize(n_components);
    constants_.resize(n_components);
    sum_k_gamma_.assign(n_components, 0.0);
    sum_k_x_.assign(n_components, 0.0);
    sum_k_xx_.assign(n_components, 0.0);
    refresh();
}

void GaussianMixModel1D::refresh() {
    for (int k = 0; k < n_components_; ++k) {
        inv_std_[k] = 1.0 / std::sqrt(vars_[k]);
        constants_[k] = log_weights_[k] - 0.5 * (std::log(2.0 * PI) + std::log(vars_[k]));
    }
}

void GaussianMixModel1D::loglikelihood(Real x, Real *probs) const {
    for (int k = 0; k < n_components_; ++k) {
        const Real z = (x - means_[k]) * inv_std_[k];
        probs[k] = constants_[k] - 0.5 * z * z;
    }
}

void GaussianMixModel1D::emission(const Real *obs, Real *probs, int num) const {
    if (disable_) {
        for (int i = 0; i < num; ++i) {
            probs[i] = NEGINF;
        }
        return;
    }
    thread_local std::vector<Real> scores;
    scores.resize(n_components_);
    for (int i = 0; i < num; ++i) {
        loglikelihood(obs[i], scores.data());
        probs[i] = logsumexp(scores.data(), n_components_);
    }
}

void GaussianMixModel1D::score(const Real *obs, Real *probs, int num) const { emission(obs, probs, num); }

void GaussianMixModel1D::accumulate(const Real *x, const Real *gamma, int n) {
    if (frozen_)
        return;
    thread_local std::vector<Real> scores;
    scores.resize(n_components_);
    for (int i = 0; i < n; ++i) {
        if (gamma[i] == NEGINF)
            continue;
        if (n_components_ == 1) {
            scores[0] = 0.0;
        } else {
            loglikelihood(x[i], scores.data());
            log_normalize(scores.data(), n_components_);
        }
        for (int k = 0; k < n_components_; ++k) {
            const Real weight = std::exp(gamma[i] + scores[k]);
            sum_k_gamma_[k] += weight;
            sum_k_x_[k] += weight * x[i];
            sum_k_xx_[k] += weight * x[i] * x[i];
        }
    }
}

void GaussianMixModel1D::reset() {
    std::fill(sum_k_gamma_.begin(), sum_k_gamma_.end(), 0.0);
    std::fill(sum_k_x_.begin(), sum_k_x_.end(), 0.0);
    std::fill(sum_k_xx_.begin(), sum_k_xx_.end(), 0.0);
}

void GaussianMixModel1D::update() {
    if (frozen_) {
        reset();
        return;
    }
    const Real total = std::accumulate(sum_k_gamma_.begin(), sum_k_gamma_.end(), Real(0));
    coverage_ = total;
    if (total <= 1e-8) {
        reset();
        return;
    }
    for (int k = 0; k < n_components_; ++k) {
        const Real count = sum_k_gamma_[k];
        log_weights_[k] = count > 0.0 ? std::log(count) - std::log(total) : NEGINF;
        if (count <= 0.0)
            continue;
        means_[k] = sum_k_x_[k] / count;
        const Real var = sum_k_xx_[k] / count - means_[k] * means_[k] + MINVAL;
        if (std::isfinite(var) && var > 0.0)
            vars_[k] = var;
    }
    refresh();
    reset();
}

void GaussianMixModel1D::update(GaussianMixModel1D **em, int size) {
    if (size <= 0)
        return;
    if (!em || !em[0])
        throw std::invalid_argument("GMM1D: null shared model");
    const int K = em[0]->n_components_;
    std::unordered_set<GaussianMixModel1D *> seen;
    for (int i = 0; i < size; ++i) {
        if (!em[i] || em[i]->n_components_ != K || !seen.insert(em[i]).second)
            throw std::invalid_argument("GMM1D: incompatible or duplicate shared model");
    }
    std::vector<Real> totals(size, 0.0), counts(K, 0.0), centered(K, 0.0);
    for (int i = 0; i < size; ++i) {
        auto *model = em[i];
        if (model->frozen_)
            continue;
        for (int k = 0; k < K; ++k) {
            const Real count = model->sum_k_gamma_[k];
            totals[i] += count;
            counts[k] += count;
            if (count > 0.0) {
                centered[k] += model->sum_k_xx_[k] - (model->sum_k_x_[k] / count) * model->sum_k_x_[k];
            }
        }
    }
    for (int i = 0; i < size; ++i) {
        if (!em[i]->frozen_) {
            em[i]->coverage_ = totals[i];
        }
    }
    for (int k = 0; k < K; ++k) {
        const Real var = counts[k] > 0.0 ? centered[k] / counts[k] + MINVAL : NEGINF;
        for (int i = 0; i < size; ++i) {
            auto *model = em[i];
            if (model->frozen_)
                continue;
            const Real count = model->sum_k_gamma_[k];
            if (count > 0.0)
                model->means_[k] = model->sum_k_x_[k] / count;
            if (std::isfinite(var) && var > 0.0)
                model->vars_[k] = var;
            if (totals[i] > 0.0)
                model->log_weights_[k] = count > 0.0 ? std::log(count) - std::log(totals[i]) : NEGINF;
        }
    }
    for (int i = 0; i < size; ++i) {
        em[i]->refresh();
        em[i]->reset();
    }
}

std::vector<Real> GaussianMixModel1D::save() {
    std::vector<Real> values;
    values.reserve(3 * n_components_);
    for (int k = 0; k < n_components_; ++k) {
        values.push_back(std::exp(log_weights_[k]));
        values.push_back(means_[k]);
        values.push_back(vars_[k]);
    }
    return values;
}

void GaussianMixModel1D::setValues(const Real *values, int n) {
    if (!values || n != 3 * n_components_)
        throw std::invalid_argument("GMM1D: expected weight, mean, variance per component");
    std::vector<Real> weights(n_components_);
    for (int k = 0; k < n_components_; ++k) {
        const Real *v = values + 3 * k;
        if (!std::isfinite(v[0]) || v[0] < 0.0 || !std::isfinite(v[1]) || !std::isfinite(v[2]) || v[2] <= 0.0)
            throw std::invalid_argument("GMM1D: invalid parameters");
        weights[k] = v[0] > 0.0 ? std::log(v[0]) : NEGINF;
    }
    if (!std::isfinite(log_normalize(weights.data(), n_components_)))
        throw std::invalid_argument("GMM1D: all component weights are zero");
    log_weights_ = std::move(weights);
    for (int k = 0; k < n_components_; ++k) {
        means_[k] = values[3 * k + 1];
        vars_[k] = values[3 * k + 2];
    }
    reset();
    refresh();
}

Real GaussianMixModel1D::coverage() { return coverage_; }

void GaussianMixModel1D::setCoverage(const Real val) { coverage_ = val; }

void GaussianMixModel1D::disable(const Real cov) {
    if (coverage_ < cov) {
        disable_ = true;
    }
}
