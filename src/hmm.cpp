/*
 *  Project: Signal Map
 *  Author:  Yuanjie Li
 *  Date:    2025-08-07
 *  License: MIT
 */
#include "hmm.h"
#include <exception>
#include <omp.h>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include "gaussianmixmodel1d.h"
#include "mymath.hpp"
#include "signalmath.hpp"
#include "sparsematrix.h"
#include "sparsetransition.h"

namespace {
    struct BeamNode {
        int state;
        int parent;
        Real score;
    };
} // namespace

Real HMM::update(const HMMMethod &method) {
    if (method.emission) {
        std::unordered_set<EmissionModel *> seen;
        std::vector<EmissionModel *> unique_emit;
        for (auto *model: _hmm_model->emissions) {
            if (seen.insert(model).second) {
                unique_emit.push_back(model);
            }
        }
        if (method.shared_cov) {
            std::vector<GaussianMixModel1D *> em_list;
            for (auto *model: unique_emit) {
                em_list.push_back(dynamic_cast<GaussianMixModel1D *>(model));
            }
            GaussianMixModel1D::update(em_list.data(), static_cast<int>(em_list.size()));
        } else {
            for (auto *model: unique_emit) {
                model->update();
            }
        }
    }
    if (method.transition) {
        _hmm_model->transition.update();
    }
    if (method.initial) {
        _hmm_model->initials.update();
    }
    const Real res = residual_;
    residual_ = 0;
    return res;
}

void HMM::infer(const std::vector<std::vector<Real>> &datas, const int data_dim, std::vector<std::vector<int>> &labels,
                const int beam_width) {
#pragma omp parallel for
    for (int i = 0; i < datas.size(); i++) {
        const int data_size = datas[i].size() / data_dim;
        if (labels[i].size() != data_size) {
            labels[i].resize(data_size);
        }
        beam_search(datas[i].data(), labels[i].data(), labels[i].size(), data_dim, beam_width);
    }
}

void HMM::EM_step(std::vector<HMMModel> &hmmmodel, const std::vector<std::vector<Real>> &datas, const int data_dim,
                  const HMMMethod &method, const std::vector<AdjList<int>> &adj_lists) {
    const int nbatch = datas.size();
    std::vector<std::vector<Real>> epsilons;
    std::vector<MixMatrix> gammas;
    gammas.reserve(nbatch);
    epsilons.reserve(nbatch);
    std::vector<SparseTransition *> transits(nbatch);
    std::vector<EmissionList *> emissions(nbatch);
    std::vector<InitialState *> initials(nbatch);
    for (int t = 0; t < nbatch; ++t) {
        if (method.sub_graph) {
            transits[t] = &(hmmmodel[t].transition);
            emissions[t] = &(hmmmodel[t].emissions);
            initials[t] = &(hmmmodel[t].initials);
        } else {
            transits[t] = &(_hmm_model->transition);
            emissions[t] = &(_hmm_model->emissions);
            initials[t] = &(_hmm_model->initials);
        }
        const int coo_num = transits[t]->num_values();
        const int state = transits[t]->num_states();
        gammas.emplace_back(adj_lists[t], state, NEGINF);
        epsilons.emplace_back(coo_num, NEGINF);
    }
    Real total_residual = 0;
    // E-step
#pragma omp parallel for reduction(+ : total_residual)
    for (int i = 0; i < datas.size(); ++i) {
        const SparseTransition &transit = *(transits[i]);
        const EmissionList &emission_list = *(emissions[i]);
        const InitialState &initial_state = *(initials[i]);
        const int state = transit.num_states();
        const Real *data = datas[i].data();
        const int data_size = datas[i].size() / data_dim;
        MixMatrix &gamma = gammas[i];
        Real *epsilon = nullptr;
        if (method.transition) {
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
                emission_list[alpha.indices[j]]->emission(&data[t * data_dim], &alpha.data[j], 1);
            }
        }
        MixMatrix emit_prob(gamma);
        alpha_pre = gamma.get_row(0);
        for (int j = 0; j < alpha_pre.size; ++j) {
            alpha_pre.data[j] += initial_state.prob[alpha_pre.indices[j]];
        }
        coeff[0] = log_normalize(alpha_pre.data, alpha_pre.size);
        for (int t = 1; t < data_size; ++t) {
            alpha = gamma.get_row(t);
            alpha_pre = gamma.get_row(t - 1);
            transit.mulVM(alpha_pre, dense_collector.data());
            alpha.add(dense_collector.data());
            coeff[t] = log_normalize(alpha.data, alpha.size);
        }
        // backward
        beta = emit_prob.get_row(data_size - 1);
        std::fill_n(beta.data, beta.size, 0.0);
        for (int t = data_size - 2; t >= 0; --t) {
            beta_view = emit_prob.get_row(t + 1);
            vec_add(beta.data, beta_view.data, beta.size);
            beta_view = beta;
            vec_add(beta_view.data, -coeff[t + 1], beta_view.size);
            alpha = gamma.get_row(t);
            if (method.transition) {
                transit.expectation(alpha, beta_view, epsilon);
            }
            transit.mulMV(beta_view, dense_collector.data());
            beta = emit_prob.get_row(t);
            beta_view = beta;
            beta_view.set(dense_collector.data());
            vec_add(alpha.data, beta_view.data, beta_view.size);
            log_normalize(alpha.data, alpha.size);
        }
        Real residual = 0;
        for (int t = 0; t < data_size; t++) {
            residual += coeff[t] / data_size;
        }
        total_residual += residual;
    }
    // M-step
    if (method.initial) {
        for (int i = 0; i < nbatch; ++i) {
            SparseVectorView vec = gammas[i].get_row(0);
            initials[i]->accumulate(vec);
            if (method.sub_graph) {
                _hmm_model->initials.accumulate_ref(initials[i], hmmmodel[i].parent_id);
            }
        }
    }
    if (method.emission) {
        std::vector<Real> data_all;
        for (int i = 0; i < nbatch; ++i) {
            data_all.insert(data_all.end(), datas[i].begin(), datas[i].end());
            gammas[i].transpose();
        }
        std::unordered_map<EmissionModel *, std::vector<std::pair<int, int>>> seen;
        std::vector<EmissionModel *> unique_key;
        std::vector<std::vector<std::pair<int, int>>> unique_value;
        if (method.sub_graph) {
            for (int i = 0; i < nbatch; ++i) {
                for (int j = 0; j < hmmmodel[i].emissions.size(); ++j) {
                    EmissionModel *em = hmmmodel[i].emissions[j];
                    if (seen.find(em) == seen.end()) {
                        seen[em] = std::vector<std::pair<int, int>>({});
                    }
                    seen[em].push_back({i, j});
                }
            }
        } else {
            for (int j = 0; j < _hmm_model->emissions.size(); ++j) {
                EmissionModel *em = _hmm_model->emissions[j];
                if (seen.find(em) == seen.end()) {
                    seen[em] = std::vector<std::pair<int, int>>({});
                }
                for (int i = 0; i < nbatch; ++i) {
                    seen[em].push_back({i, j});
                }
            }
        }
        for (const auto &[key, value]: seen) {
            unique_key.emplace_back(key);
            unique_value.emplace_back(value);
        }
        const int total_frames = data_all.size() / data_dim;
        std::vector<int> frame_offsets(datas.size());
        int offset = 0;
        for (int b = 0; b < nbatch; ++b) {
            frame_offsets[b] = offset;
            offset += datas[b].size() / data_dim;
        }
#pragma omp parallel for
        for (int k = 0; k < unique_key.size(); ++k) {
            std::vector weights(total_frames, NEGINF);
            for (const auto &entry: unique_value[k]) {
                const int frame_offset = frame_offsets[entry.first];
                SparseVectorView vec = gammas[entry.first].get_row(entry.second);
                if (vec.size == 0) {
                    continue;
                }
                for (int t = 0; t < vec.size; ++t) {
                    const int frame = frame_offset + vec.indices[t];
                    weights[frame] = logsumexp2x(weights[frame], vec.data[t]);
                }
            }
            unique_key[k]->accumulate(data_all.data(), weights.data(), total_frames);
        }
    }
    if (method.transition) {
        for (int i = 0; i < datas.size(); ++i) {
            transits[i]->accumulate(epsilons[i].data(), 1);
            if (method.sub_graph) {
                _hmm_model->transition.accumulate_ref(transits[i], hmmmodel[i].parent_edge);
            }
        }
    }
    residual_ += total_residual;
    if (!std::isfinite(residual_)) {
        throw std::runtime_error("HMM: non-finite likelihood");
    }
}

Real HMM::beam_search(const Real *data, int *label, const int n, const int m, const int beam_width) {
    const int states = _hmm_model->transition.num_states();
    if (n <= 0 || m <= 0 || states <= 0 || beam_width <= 0) {
        throw std::invalid_argument("viterbi: invalid dimensions or beam width");
    }

    const int width = std::min(beam_width, states);
    std::fill_n(label, n, -1);
    std::vector<std::vector<BeamNode>> history(n);
    std::vector<BeamNode> candidates;
    candidates.reserve(states);
    std::vector<Real> best(states, NEGINF);
    std::vector<int> parents(states, -1);
    std::vector<int> touched;
    touched.reserve(states);

    auto better = [](const BeamNode &a, const BeamNode &b) {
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
        if (!std::isfinite(_hmm_model->initials.prob[s])) {
            continue;
        }
        Real emission;
        _hmm_model->emissions[s]->emission(data, &emission, 1);
        const Real score = _hmm_model->initials.prob[s] + emission;
        if (std::isfinite(score)) {
            candidates.push_back({s, -1, score});
        }
    }
    if (candidates.empty()) {
        return NEGINF;
    }
    prune();
    history[0].assign(candidates.begin(), candidates.end());
    for (int t = 1; t < n; ++t) {
        candidates.clear();
        touched.clear();
        const auto &previous = history[t - 1];
        for (int p = 0; p < static_cast<int>(previous.size()); ++p) {
            const BeamNode &node = previous[p];
            const SparseVectorView edges = _hmm_model->transition.get_row(node.state);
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
        const Real *observation = data + static_cast<size_t>(t) * m;
        for (int target: touched) {
            Real emission;
            _hmm_model->emissions[target]->emission(observation, &emission, 1);
            const Real score = best[target] + emission;
            if (std::isfinite(score)) {
                candidates.push_back({target, parents[target], score});
            }
            best[target] = NEGINF;
            parents[target] = -1;
        }
        if (candidates.empty()) {
            return NEGINF;
        }
        prune();
        history[t].assign(candidates.begin(), candidates.end());
    }

    const auto &last = history.back();
    int index = 0;
    for (int k = 1; k < static_cast<int>(last.size()); ++k) {
        if (better(last[k], last[index])) {
            index = k;
        }
    }
    const Real score = last[index].score;
    for (int t = n - 1; t >= 0; --t) {
        const BeamNode &node = history[t][index];
        label[t] = node.state;
        index = node.parent;
    }
    return score;
}
void HMM::infer(const std::vector<std::vector<Real>> &datas, const int data_dim, std::vector<std::vector<int>> &labels,
                const std::vector<AdjList<int>> &bands) {
    labels.resize(datas.size());
#pragma omp parallel for
    for (int i = 0; i < static_cast<int>(datas.size()); ++i) {
        labels[i].assign(bands[i].size(), -1);
        viterbi(datas[i].data(), labels[i].data(), bands[i].size(), data_dim, bands[i]);
    }
}

Real HMM::viterbi(const Real *data, int *label, int n, int m, const AdjList<int> &band) {
    std::vector<std::vector<BeamNode>> history(n);
    std::unordered_map<int, int> previous;
    for (int t = 0; t < n; ++t) {
        auto &current = history[t];
        for (int state: band[t]) {
            Real best = NEGINF;
            int parent = -1;
            if (t == 0) {
                best = _hmm_model->initials.prob[state];
            } else {
                const auto incoming = _hmm_model->transition.get_col(state);
                for (int e = 0; e < incoming.size; ++e) {
                    auto it = previous.find(incoming.indices[e]);
                    if (it == previous.end())
                        continue;
                    const auto &node = history[t - 1][it->second];
                    const Real score = node.score + incoming.data[e];
                    if (score > best || (std::isfinite(score) && score == best &&
                                         (parent < 0 || node.state < history[t - 1][parent].state))) {
                        best = score;
                        parent = it->second;
                    }
                }
            }
            if (!std::isfinite(best)) {
                continue;
            }
            Real emission;
            _hmm_model->emissions[state]->emission(data + static_cast<size_t>(t) * m, &emission, 1);
            if (std::isfinite(best + emission)) {
                current.push_back({state, parent, best + emission});
            }
        }
        if (current.empty()) {
            return NEGINF;
        }
        previous.clear();
        for (int k = 0; k < static_cast<int>(current.size()); ++k) {
            previous.emplace(current[k].state, k);
        }
    }
    int index = 0;
    const auto &last = history.back();
    for (int k = 1; k < static_cast<int>(last.size()); ++k)
        if (last[k].score > last[index].score ||
            (last[k].score == last[index].score && last[k].state < last[index].state)) {
            index = k;
        }
    const Real score = last[index].score;
    for (int t = n - 1; t >= 0; --t) {
        const auto &node = history[t][index];
        label[t] = node.state;
        index = node.parent;
    }
    return score;
}


std::vector<Real> HMM::likelihood(std::vector<HMMModel> &hmmmodel, const std::vector<std::vector<Real>> &datas,
                                  const int data_dim, const HMMMethod &method,
                                  const std::vector<AdjList<int>> &adj_lists) {
    const int nbatch = datas.size();
    std::vector<MixMatrix> gammas;
    gammas.reserve(nbatch);
    std::vector<SparseTransition *> transits(nbatch);
    std::vector<EmissionList *> emissions(nbatch);
    std::vector<InitialState *> initials(nbatch);
    for (int t = 0; t < nbatch; ++t) {
        if (method.sub_graph) {
            transits[t] = &(hmmmodel[t].transition);
            emissions[t] = &(hmmmodel[t].emissions);
            initials[t] = &(hmmmodel[t].initials);
        } else {
            transits[t] = &(_hmm_model->transition);
            emissions[t] = &(_hmm_model->emissions);
            initials[t] = &(_hmm_model->initials);
        }
        const int state = transits[t]->num_states();
        gammas.emplace_back(adj_lists[t], state, NEGINF);
    }
    std::vector<Real> scores(nbatch, NEGINF);
#pragma omp parallel for
    for (int i = 0; i < datas.size(); ++i) {
        const SparseTransition &transit = *(transits[i]);
        const EmissionList &emission_list = *(emissions[i]);
        const InitialState &initial_state = *(initials[i]);
        const int state = transit.num_states();
        const Real *data = datas[i].data();
        const int data_size = datas[i].size() / data_dim;
        MixMatrix &gamma = gammas[i];
        SparseVectorView alpha_pre;
        SparseVectorView alpha;
        std::vector<Real> dense_collector(state);
        // forward
        for (int t = 0; t < data_size; ++t) {
            alpha = gamma.get_row(t);
            for (int j = 0; j < alpha.size; ++j) {
                emission_list[alpha.indices[j]]->emission(&data[t * data_dim], &alpha.data[j], 1);
            }
        }
        MixMatrix emit_prob(gamma);
        alpha_pre = gamma.get_row(0);
        for (int j = 0; j < alpha_pre.size; ++j) {
            alpha_pre.data[j] += initial_state.prob[alpha_pre.indices[j]];
        }
        for (int t = 1; t < data_size; ++t) {
            alpha = gamma.get_row(t);
            alpha_pre = gamma.get_row(t - 1);
            transit.mulVM(alpha_pre, dense_collector.data());
            alpha.add(dense_collector.data());
        }
        scores[i] = logsumexp(alpha.data, alpha.size);
    }
    return scores;
}
