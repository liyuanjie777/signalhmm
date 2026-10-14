/*
 *  Project: Signal Map
 *  Author:  Yuanjie Li
 *  Date:    2025-08-07
 *  License: MIT
 */
#include "hmm.h"
#include "mymath.hpp"
#include "sparsematrix.h"
#include "signalmath.hpp"
#include <omp.h>

#include "gaussianmixmodel.h"
#include "sparsetransition.h"

struct BeamNode {
    int state;
    int parent;
    Real score;
};

HMM::HMM(const std::vector<EmissionModel*>& emit, SparseTransition* transit, std::vector<Real>& prob_pi)
    :emit_(emit), transit_(transit), pi_(prob_pi) {
    pi_cache_.assign(pi_.size(), -std::numeric_limits<Real>::infinity());
    for (int i = 0; i < emit_.size(); ++i) {
        EmissionModel* ptr_i = emit_[i];
        bool found = false;
        for (auto& group : shared_emit_) {
            int j = group[0];
            if (emit_[j] == ptr_i) {
                group.push_back(i);
                found = true;
                break;
            }
        }
        if (!found) {
            shared_emit_.push_back({i});
        }
    }
}

Real HMM::update(const char* method) {

    if (std::strchr(method, 'e') != nullptr) {
        if (std::strchr(method, 's') != nullptr) {
            std::vector<GaussianMixModel*> em_list;
            for (auto & k : shared_emit_) {
                em_list.push_back(dynamic_cast<std::vector<GaussianMixModel *>::value_type>(emit_[k[0]]));
            }
            GaussianMixModel::update(em_list.data() + 1, em_list.size() - 1);
        }
        for (auto & k : emit_) {
            k->update();
        }
    }
    if (std::strchr(method, 't') != nullptr) {
        transit_->update();
    }
    if (std::strchr(method, 'p') != nullptr) {
        log_normalize(pi_cache_.data(), pi_cache_.size());
        for (int i = 0; i < pi_.size(); ++i) {
            pi_[i] = pi_cache_[i];
        }
        pi_cache_.assign(pi_cache_.size(), -std::numeric_limits<Real>::infinity());
    }
    const Real res = residual_;
    residual_ = 0;
    return res;
}

void HMM::infer(
    const std::vector<std::vector<Real>>& datas,
    std::vector<std::vector<int>>& labels,
    const int data_dim,
    const int beam_width) const {

#pragma omp parallel for
    for (int i = 0; i < datas.size(); i++) {
        const int data_size = datas[i].size() / data_dim;
        if (labels[i].size() != data_size) {
            labels[i].resize(data_size);
        }
        viterbi(datas[i].data(), labels[i].data(), labels[i].size(), data_dim, beam_width);
    }
}

void HMM::EM_step(const std::vector<std::vector<Real>>& datas, const int data_dim, const char* method, const std::vector<std::vector<std::vector<int>>>& adj_lists) {
    const int coo_num = transit_->num_values();
    const int state = transit_->num_states();
    std::vector<Real> epsilons(coo_num * datas.size(), -std::numeric_limits<Real>::infinity());
    std::vector<MixMatrix> gammas;

    for (int t = 0; t < adj_lists.size(); ++t) {
        std::vector<int> coo_x;
        std::vector<int> coo_y;
        for (int i = 0; i < adj_lists[t].size(); ++i) {
            for (int j = 0; j < adj_lists[t][i].size(); ++j) {
                coo_x.push_back(i);
                coo_y.push_back(adj_lists[t][i][j]);
            }
        }
        gammas.emplace_back(coo_x.data(), coo_y.data(), coo_x.size(), adj_lists[t].size(), state, -std::numeric_limits<Real>::infinity());
    }

    Real total_residual = 0;
    //E-step
#pragma omp parallel for reduction(+ : total_residual)
    for (int i = 0; i < datas.size(); ++i) {
        const Real* data = datas[i].data();
        const int data_size = datas[i].size() / data_dim;
        MixMatrix& gamma = gammas[i];
        Real* epsilon = nullptr;
        if (std::strchr(method, 't') != nullptr) {
            epsilon = epsilons.data() + coo_num * i;
        }

        SparseVector beta;
        SparseVectorView beta_view;
        SparseVectorView alpha_pre;
        SparseVectorView alpha;
        std::vector<Real> dense_collector(state);
        std::vector<Real> coeff(data_size, 0.0);
        // forward
        for (int t = 0; t < data_size; ++t) {
            alpha = gamma.get_row(t);
            for (int j = 0; j < alpha.size; ++j) {
                emit_[alpha.indices[j]]->emission(&data[t * data_dim], &alpha.data[j], 1);
            }
        }
        MixMatrix emit_prob(gamma);
        alpha_pre = gamma.get_row(0);
        alpha_pre.add(pi_.data());
        coeff[0] = log_normalize(alpha_pre.data, alpha_pre.size);
        for (int t = 1; t < data_size; ++t) {
            alpha = gamma.get_row(t);
            alpha_pre = gamma.get_row(t - 1);
            transit_->mulVM(alpha_pre, dense_collector.data());
            alpha.add(dense_collector.data());
            coeff[t] = log_normalize(alpha.data, alpha.size);
        }
        //backward
        beta = emit_prob.get_row(data_size - 1);
        std::fill_n(beta.data, beta.size, 0.0);
        for (int t = data_size - 2; t >= 0; --t) {
            beta_view = emit_prob.get_row(t + 1);
            vec_add(beta.data, beta_view.data, beta.size);
            beta_view = beta;
            vec_add(beta_view.data, -coeff[t + 1], beta_view.size);
            alpha = gamma.get_row(t);
            if (std::strchr(method, 't') != nullptr) {
                transit_->epsilon_E_step(alpha, beta_view, epsilon);
            }
            transit_->mulMV(beta_view, dense_collector.data());
            beta = emit_prob.get_row(t);
            beta_view = beta;
            beta_view.set(dense_collector.data());
            vec_add(alpha.data, beta_view.data, beta_view.size);
            log_normalize(alpha.data, alpha.size);
        }
        Real residual = 0;
        for(int t = 0;t < data_size; t++) {
            residual += coeff[t] / data_size;
        }
        total_residual += residual;
    }
    // M-step
    if (std::strchr(method, 'p') != nullptr) {
        for (int i = 0; i < datas.size(); ++i) {
            SparseVectorView vec = gammas[i].get_row(0);
            for (int t = 0; t < vec.size; ++t) {
                const int j = vec.indices[t];
                pi_cache_[j] = logsumexp2x(pi_cache_[j], vec.data[t]);
            }
        }
    }
    if (std::strchr(method, 'e') != nullptr)
    {
        std::vector<Real> data_all;
        for (int i = 0; i < datas.size(); ++i) {
            data_all.insert(data_all.end(), datas[i].begin(), datas[i].end());
            gammas[i].transpose();
        }
#pragma omp parallel for
        for (int k = 0; k < shared_emit_.size(); ++k) {
            int total_frames = data_all.size() / data_dim;
            std::vector<Real> gamma(total_frames, -std::numeric_limits<Real>::infinity());
            for (int s = 0; s < shared_emit_[k].size(); ++s) {
                int frame_offset = 0;
                int j = shared_emit_[k][s];
                for (int b = 0; b < datas.size(); ++b) {
                    SparseVectorView vec = gammas[b].get_row(j);
                    for (int t = 0; t < vec.size; ++t) {
                        Real gamma_t = gamma[frame_offset + vec.indices[t]];
                        gamma[frame_offset + vec.indices[t]] = logsumexp2x(gamma_t, vec.data[t]);
                    }
                    frame_offset += datas[b].size() / data_dim;
                }
            }
            int j = shared_emit_[k][0];
            emit_[j]->accumulate(data_all.data(), gamma.data(), gamma.size());
        }
    }
    if (std::strchr(method, 't') != nullptr) {
        transit_->epsilon_M_step(epsilons.data(), datas.size());
    }
    residual_ += total_residual;
}

void HMM::EM_step_ref(const std::vector<std::vector<Real>> &datas, const std::vector<std::vector<int>>& refs, const int data_dim,
                      const char *method, const std::vector<std::vector<std::vector<int>>> &adj_lists) {
    Real neg_inf = -std::numeric_limits<Real>::infinity();
    std::vector<std::vector<Real>> epsilons;
    std::vector<MixMatrix> gammas;
    std::vector<SparseTransition> transit_ref(datas.size());
    for (int t = 0; t < datas.size(); ++t) {
        transit_->ref(refs[t], transit_ref[t]);
        const int coo_num = transit_ref[t].num_values();
        const int state = transit_ref[t].num_states();
        std::vector<int> coo_x;
        std::vector<int> coo_y;
        for (int i = 0; i < adj_lists[t].size(); ++i) {
            for (int pos : adj_lists[t][i]) {
                coo_x.push_back(i);
                coo_y.push_back(pos);
            }
        }
        gammas.emplace_back(coo_x.data(), coo_y.data(), coo_x.size(), adj_lists[t].size(), state, neg_inf);
        epsilons.emplace_back(coo_num, -std::numeric_limits<Real>::infinity());
    }
    Real total_residual = 0;
    //E-step
#pragma omp parallel for reduction(+ : total_residual)
    for (int i = 0; i < datas.size(); ++i) {
        const int state = transit_ref[i].num_states();
        const Real* data = datas[i].data();
        const int data_size = datas[i].size() / data_dim;
        MixMatrix& gamma = gammas[i];
        Real* epsilon = nullptr;
        if (std::strchr(method, 't') != nullptr) {
            epsilon = epsilons[i].data();
        }

        SparseVector beta;
        SparseVectorView beta_view;
        SparseVectorView alpha_pre;
        SparseVectorView alpha;
        std::vector<Real> dense_collector(state);
        std::vector<Real> coeff(data_size, 0.0);
        // forward
        for (int t = 0; t < data_size; ++t) {
            alpha = gamma.get_row(t);
            for (int j = 0; j < alpha.size; ++j) {
                const int parent_state = refs[i][alpha.indices[j]];
                emit_[parent_state]->emission(&data[t * data_dim], &alpha.data[j], 1);
            }
        }
        MixMatrix emit_prob(gamma);
        alpha_pre = gamma.get_row(0);
        for (int k = 0; k < alpha_pre.size; ++k) {
            const int pos = alpha_pre.indices[k];
            if (pos == 0) {
                alpha_pre.data[k] += pi_[refs[i][0]];
            } else {
                alpha_pre.data[k] = neg_inf;
            }
        }
        coeff[0] = log_normalize(alpha_pre.data, alpha_pre.size);
        for (int t = 1; t < data_size; ++t) {
            alpha = gamma.get_row(t);
            alpha_pre = gamma.get_row(t - 1);
            transit_ref[i].mulVM(alpha_pre, dense_collector.data());
            alpha.add(dense_collector.data());
            coeff[t] = log_normalize(alpha.data, alpha.size);
        }
        //backward
        beta = emit_prob.get_row(data_size - 1);
        std::fill_n(beta.data, beta.size, 0.0);
        for (int t = data_size - 2; t >= 0; --t) {
            beta_view = emit_prob.get_row(t + 1);
            vec_add(beta.data, beta_view.data, beta.size);
            beta_view = beta;
            vec_add(beta_view.data, -coeff[t + 1], beta_view.size);
            alpha = gamma.get_row(t);
            if (std::strchr(method, 't') != nullptr) {
                transit_ref[i].epsilon_E_step(alpha, beta_view, epsilon);
            }
            transit_ref[i].mulMV(beta_view, dense_collector.data());
            beta = emit_prob.get_row(t);
            beta_view = beta;
            beta_view.set(dense_collector.data());
            vec_add(alpha.data, beta_view.data, beta_view.size);
            log_normalize(alpha.data, alpha.size);
        }
        Real residual = 0;
        for(int t = 0; t < data_size; t++) {
            residual += coeff[t] / data_size;
        }
        total_residual += residual;
    }
    // M-step
    if (std::strchr(method, 'p') != nullptr) {
        for (int i = 0; i < datas.size(); ++i) {
            SparseVectorView vec = gammas[i].get_row(0);
            for (int t = 0; t < vec.size; ++t) {
                const int parent_state = refs[i][vec.indices[t]];
                pi_cache_[parent_state] = logsumexp2x(pi_cache_[parent_state], vec.data[t]);
            }
        }
    }
    if (std::strchr(method, 'e') != nullptr) {
        std::vector<Real> data_all;
        for (int i = 0; i < datas.size(); ++i) {
            data_all.insert(data_all.end(), datas[i].begin(), datas[i].end());
            gammas[i].transpose();
        }
        std::vector<int> state_to_group(emit_.size(), -1);
        for (int k = 0; k < shared_emit_.size(); ++k) {
            for (int state : shared_emit_[k]) {
                state_to_group[state] = k;
            }
        }
        std::vector<std::vector<std::array<int , 2>>> positions(shared_emit_.size());
        for (int b = 0; b < refs.size(); ++b) {
            for (int pos = 0; pos < refs[b].size(); ++pos) {
                const int state = refs[b][pos];
                const int group = state_to_group[state];
                positions[group].push_back({b, pos});
            }
        }
        const int total_frames = data_all.size() / data_dim;
        std::vector<int> frame_offsets(datas.size());
        int offset = 0;
        for (int b = 0; b < datas.size(); ++b) {
            frame_offsets[b] = offset;
            offset += datas[b].size() / data_dim;
        }
#pragma omp parallel for
        for (int k = 0; k < shared_emit_.size(); ++k) {
            if (positions[k].empty()) {
                continue;
            }
            EmissionModel* model = emit_[shared_emit_[k][0]];
            std::vector<Real> weights(total_frames, neg_inf);
            for (const auto& entry : positions[k]) {
                const int frame_offset = frame_offsets[entry[0]];
                SparseVectorView vec = gammas[entry[0]].get_row(entry[1]);
                for (int t = 0; t < vec.size; ++t) {
                    const int frame = frame_offset + vec.indices[t];
                    weights[frame] = logsumexp2x(weights[frame], vec.data[t]);
                }
            }
            model->accumulate(data_all.data(), weights.data(), total_frames);
        }
    }
    if (std::strchr(method, 't') != nullptr) {
        for (int i = 0; i < datas.size(); ++i) {
            transit_ref[i].epsilon_M_step(epsilons[i].data(), 1);
            transit_->merge(transit_ref[i]);
        }
    }
    residual_ += total_residual;
}

Real HMM::viterbi(const Real* data, int* label, const int n, const int m, const int beam_width) const {
    const int states = transit_->num_states();
    const Real neg_inf = -std::numeric_limits<Real>::infinity();
    if (n <= 0 || m <= 0 || states <= 0 || beam_width <= 0) {
        throw std::invalid_argument("viterbi: invalid dimensions or beam width");
    }

    const int width = std::min(beam_width, states);
    std::fill_n(label, n, -1);
    std::vector<std::vector<BeamNode>> history(n);
    std::vector<BeamNode> candidates;
    candidates.reserve(states);
    std::vector<Real> best(states, neg_inf);
    std::vector<int> parents(states, -1);
    std::vector<int> touched;
    touched.reserve(states);

    auto better = [](const BeamNode& a, const BeamNode& b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.state < b.state;
    };

    auto prune = [&]() {
        if (candidates.size() > static_cast<size_t>(width)) {
            std::nth_element(candidates.begin(), candidates.begin() + width, candidates.end(), better);
            candidates.resize(width);
        }
    };
    for (int s = 0; s < states; ++s) {
        if (!std::isfinite(pi_[s])) {
            continue;
        }
        Real emission;
        emit_[s]->emission(data, &emission, 1);
        const Real score = pi_[s] + emission;
        if (std::isfinite(score)) {
            candidates.push_back({s, -1, score});
        }
    }
    if (candidates.empty()) {
        return neg_inf;
    }
    prune();
    history[0].assign(candidates.begin(), candidates.end());
    for (int t = 1; t < n; ++t) {
        candidates.clear();
        touched.clear();
        const auto& previous = history[t - 1];
        for (int p = 0; p < static_cast<int>(previous.size()); ++p) {
            const BeamNode& node = previous[p];
            const SparseVectorView edges = transit_->get_row(node.state);
            for (int e = 0; e < edges.size; ++e) {
                const int target = edges.indices[e];
                const Real score = node.score + edges.data[e];
                if (!std::isfinite(score)) {
                    continue;
                }
                if (parents[target] == -1) {
                    touched.push_back(target);
                    best[target] = score;
                    parents[target] = p;
                } else if (score > best[target]) {
                    best[target] = score;
                    parents[target] = p;
                }
            }
        }
        const Real* observation = data + static_cast<size_t>(t) * m;
        for (int target : touched) {
            Real emission;
            emit_[target]->emission(observation, &emission, 1);
            const Real score = best[target] + emission;
            if (std::isfinite(score)) {
                candidates.push_back({target, parents[target], score});
            }
            best[target] = neg_inf;
            parents[target] = -1;
        }
        if (candidates.empty()) {
            return neg_inf;
        }
        prune();
        history[t].assign(candidates.begin(), candidates.end());
    }

    const auto& last = history.back();
    int index = 0;
    for (int k = 1; k < static_cast<int>(last.size()); ++k) {
        if (better(last[k], last[index])) {
            index = k;
        }
    }
    const Real score = last[index].score;
    for (int t = n - 1; t >= 0; --t) {
        const BeamNode& node = history[t][index];
        label[t] = node.state;
        index = node.parent;
    }
    return score;
}