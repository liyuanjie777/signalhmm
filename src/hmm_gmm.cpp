#include "hmm_gmm.h"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include "fileio.h"
#include "gaussianmixmodel1d.h"
#include "hmm.h"
#include "json.hpp"
#include "model.h"
#include "mymath.hpp"
#include "signalmath.hpp"
#include "sparsetransition.h"

void StepFitHMMGMM::clear() {
    for (auto &pair: _kmer_map) {
        delete pair.second;
        pair.second = nullptr;
    }
    _kmer_map.clear();
    _group_state.clear();
    _id_to_base.clear();
}

void StepFitHMMGMM::loadModel(const std::string &fn_json) {
    clear();
    _fn_src_json = fn_json;
    std::ifstream file(fn_json);
    if (!file.is_open()) {
        std::cerr << "can not read *.json!" << std::endl;
        return;
    }
    nlohmann::json data;
    file >> data;
    file.close();
    // read emission model
    for (auto &[key, val]: data["emission"].items()) {
        const int peak = val["peak"];
        _data_dim = val["dim"];
        const bool frozen = val["frozen"];
        std::vector<Real> params = val["params"];
        GaussianMixModel1D *em = new GaussianMixModel1D(peak, frozen);
        if (params.size() > 0) {
            em->setValues(params.data(), params.size());
        }
        em->setCoverage(val.at("coverage").get<Real>());
        _kmer_map[key] = em;
    }
    // get group length
    _state_number = data["nodes"].size();
    int group_size = 0;
    for (auto &j_node: data["nodes"]) {
        const int parent_id = j_node["group_id"];
        if (parent_id + 1 > group_size) {
            group_size = parent_id + 1;
        }
    }
    // set sequence map
    _group_state = std::vector<std::vector<int>>(group_size);
    // build node
    _id_to_base.assign(_state_number, '\0');
    _id_to_extend_id.assign(_state_number, 0);
    std::vector<EmissionModel *> emissions(_state_number);
    for (auto &j_node: data["nodes"]) {
        const int id = j_node["id"];
        std::string kmer = j_node["kmer"];
        _id_to_base[id] = kmer[kmer.size() / 2];
        _id_to_extend_id[id] = j_node["state_id"];
        const int group_id = j_node["group_id"];
        _group_state[group_id].push_back(id);
        if (auto it = _kmer_map.find(kmer); it != _kmer_map.end()) {
            emissions[id] = it->second;
        }
    }

    for (auto &node_ids: _group_state) {
        std::sort(node_ids.begin(), node_ids.end());
    }
    _hmm_model.emissions = emissions;
    _hmm_model.transition = SparseTransition();
    _hmm_model.initials = InitialState(std::vector<Real>(_state_number, 0.0));
    _hmm_model.parent_id = {};
    _hmm_model.parent_edge = {};
    std::vector<Real> coo_val;
    std::vector<int> coo_x;
    std::vector<int> coo_y;
    auto &edges = data["links"];
    size_t num_edges = edges.size();
    coo_x.reserve(num_edges);
    coo_y.reserve(num_edges);
    coo_val.reserve(num_edges);
    for (auto &edge: edges) {
        const int source = edge["source"];
        const int target = edge["target"];
        const Real prob = edge["prob"];
        coo_x.push_back(source);
        coo_y.push_back(target);
        coo_val.push_back(prob);
    }
    _hmm_model.transition.fill(coo_x.data(), coo_y.data(), coo_val.data(), coo_x.size(), _state_number);
    _hmm_solver = HMM(_hmm_model);
    return;
}

void StepFitHMMGMM::saveModel(const std::string &fn_json) const {
    std::ifstream input_file(_fn_src_json);
    nlohmann::json data;
    input_file >> data;
    input_file.close();

    for (auto const &[key, em_ptr]: _kmer_map) {
        std::vector<Real> params = em_ptr->save();
        data["emission"][key]["params"] = params;
        data["emission"][key]["coverage"] = em_ptr->coverage();
    }
    std::vector<int> coo_x(_hmm_model.transition.num_values());
    std::vector<int> coo_y(_hmm_model.transition.num_values());
    std::vector<Real> coo_val(_hmm_model.transition.num_values());
    _hmm_model.transition.save(coo_x.data(), coo_y.data(), coo_val.data());

    nlohmann::json links_array = nlohmann::json::array();
    for (size_t i = 0; i < coo_x.size(); ++i) {
        nlohmann::json j_edge;
        j_edge["source"] = coo_x[i];
        j_edge["target"] = coo_y[i];
        j_edge["prob"] = coo_val[i];
        links_array.push_back(j_edge);
    }
    data["links"] = links_array;

    std::ofstream output_file(fn_json);
    if (!output_file.is_open()) {
        std::cerr << "can not write *.json!" << std::endl;
    }
    output_file << std::setw(4) << data;
}

void StepFitHMMGMM::train(const std::string &fn_data, const int batch, const int max_iter, const int sampling, const HMMMethod &method, const int max_band) {
    ReadsFile readsfile;
    readsfile.load(fn_data, true);
    Real resi = 0.0;
    Real prob_pre = 0.0;
    for (int iter = 0; iter < max_iter; ++iter) {
        int count = 0;
        std::vector<Read> tags = readsfile.readChunk(batch);
        while (tags.size() > 0) {
            std::vector<std::vector<Real>> datas;
            std::vector<std::vector<int>> mvs;
            std::vector<HMMModel> refs;
            std::vector<AdjList<int>> adj_lists;
            for (int i = 0; i < tags.size(); ++i) {
                datas.push_back(tags[i].data);
                std::vector<int> mv = tags[i].mv;
                std::vector<uint32_t> refseq = get_kmer_ids(tags[i].seq, _kmer_count, _alphabeta, _kmer_count / 2);
                for (int t = 0; t < mv.size(); ++t) {
                    if (mv[t] >= 0 && mv[t] < refseq.size()) {
                        mv[t] = refseq[mv[t]];
                    }
                }
                mvs.push_back(mv);
                if (method.sub_graph) {
                    refs.emplace_back(this->generateRefGraph(mv, method.start_fix));
                }
                adj_lists.push_back(generateRefBand(mv, max_band, method));
            }
            _hmm_solver.EM_step(refs, datas, _data_dim, method, adj_lists);
            count++;
            tags = readsfile.readChunk(batch);
            if (sampling > 0 && count > sampling) {
                break;
            }
        }
        readsfile.reset();
        Real prob = _hmm_solver.update(method);
        prob /= static_cast<Real>(count * batch);
        resi = prob - prob_pre;
        prob_pre = prob;
        printf("Iter: %d, Prob: %.4f, Residual: %.6f\n", iter, prob, resi);
    }
}

void StepFitHMMGMM::infer(const std::string &fn_data, const int batch, const HMMMethod &method, const int beam, const std::string &fn_out) {
    std::fstream ofile(fn_out, std::ios::binary | std::ios::trunc | std::ios::out);
    ofile.close();
    ReadsFile readsfile;
    readsfile.load(fn_data, false);
    std::vector<Read> tags = readsfile.readChunk(batch);
    while (tags.size() > 0) {
      std::vector<std::vector<Real>> datas;
      std::vector<std::vector<int>> mvs;
      std::vector<HMMModel> refs;
      std::vector<AdjList<int>> adj_lists;
      for (int i = 0; i < tags.size(); ++i) {
        datas.push_back(tags[i].data);
        std::vector<int> mv = tags[i].mv;
        std::vector<uint32_t> refseq = get_kmer_ids(tags[i].seq, _kmer_count, _alphabeta, _kmer_count / 2);
        for (int t = 0; t < mv.size(); ++t) {
          if (mv[t] >= 0 && mv[t] < refseq.size()) {
            mv[t] = refseq[mv[t]];
          }
        }
        mvs.push_back(mv);
        if (method.sub_graph) {
          refs.emplace_back(this->generateRefGraph(mv, method.start_fix));
          adj_lists.push_back(generateRefBand(mv, beam, method));
        }
      }
      if (method.sub_graph) {
        _hmm_solver.infer(refs, datas, _data_dim, mvs, adj_lists);
        for (int i = 0; i < mvs.size(); ++i) {
          for (int j = 0; j < mvs[i].size(); ++j) {
            int local_id = mvs[i][j];
            if (local_id >= 0 && local_id < refs[i].parent_id.size()) {
              mvs[i][j] = refs[i].parent_id[local_id];
            }
          }
        }
      }
      else {
        _hmm_solver.infer(datas, _data_dim, mvs, beam);
      }
      for (size_t i = 0; i < mvs.size(); ++i) {
        std::vector<char> seq;
        int prev_node = -1;
        for (int &node_id : mvs[i]) {
          if (node_id < 0 || node_id >= static_cast<int>(_id_to_base.size())) {
            node_id = -1;
            prev_node = -1;
            continue;
          }
          if (node_id != prev_node && _id_to_extend_id[node_id] == 0) {
            seq.push_back(_id_to_base[node_id]);
          }
          prev_node = node_id;
          node_id = static_cast<int>(seq.size()) - 1;
        }
        
        tags[i].mv = std::move(mvs[i]);
        tags[i].seq = std::move(seq);
      }
      readsfile.save(fn_out, tags);
      tags = readsfile.readChunk(batch);
    }
}

HMMModel StepFitHMMGMM::generateRefGraph(const std::vector<int> &mv, const bool start_fix) {
  HMMModel subgraph;
  if (mv.empty()) {
    return subgraph;
  }
  
  std::vector<int> group_offsets;
  group_offsets.reserve(mv.size() + 1);
  subgraph.emissions.reserve(mv.size() * 2);
  subgraph.parent_id.reserve(mv.size() * 2);
  for (size_t i = 0; i < mv.size(); ++i) {
    if (i > 0 && mv[i - 1] == mv[i]) {
      continue;
    }
    group_offsets.push_back(static_cast<int>(subgraph.parent_id.size()));
    for (int global_id : _group_state[mv[i]]) {
      subgraph.emissions.push_back(_hmm_model.emissions[global_id]);
      subgraph.parent_id.push_back(global_id);
    }
  }
  const int total_node = static_cast<int>(subgraph.parent_id.size());
  group_offsets.push_back(total_node);
  
  const int seq_len = static_cast<int>(group_offsets.size()) - 1;
  AdjList<int> adj_lists;
  adj_lists.reserve(total_node);
  for (int i = 0; i < seq_len; ++i) {
    const int g_start = group_offsets[i];
    const int g_end   = group_offsets[i + 1];
    const int next_end = (i + 1 < seq_len) ? group_offsets[i + 2] : g_end;
    const int next_len = next_end - g_end;
    for (int j = g_start; j < g_end; ++j) {
      auto &row = adj_lists.emplace_back();
      row.reserve(2 + next_len);
      row.push_back(j);
      if (j + 1 < g_end) {
        row.push_back(j + 1);
      }
      for (int k = g_end; k < next_end; ++k) {
        row.push_back(k);
      }
    }
  }
  _hmm_model.transition.ref(adj_lists, subgraph.parent_id, subgraph.transition, subgraph.parent_edge);
  
  std::vector<Real> init_state(total_node, NEGINF);
  if (start_fix) {
    const int s_begin = group_offsets[0];
    const int s_end   = group_offsets[1];
    const Real log_p  = -std::log(static_cast<Real>(s_end - s_begin));
    for (int s = s_begin; s < s_end; ++s) {
      init_state[s] = log_p;
    }
  } else {
    for (int i = 0; i < total_node; ++i) {
      init_state[i] = _hmm_model.initials.prob[subgraph.parent_id[i]];
    }
  }
  subgraph.initials = InitialState(std::move(init_state));
  return subgraph;
}

AdjList<int> StepFitHMMGMM::generateRefBand(const std::vector<int> &mv, const int max_band, const HMMMethod &method) {
    const int data_length = mv.size();
    const int half_band = max_band / 2;
    
    std::vector<std::vector<int>> group_ids;
    int next_local_id = 0;
    for (int i = 0; i < data_length; ++i) {
      if (i != 0 && mv[i] == mv[i - 1]) {
        continue;
      }
      group_ids.emplace_back();
      for (int global_id : _group_state[mv[i]]) {
        group_ids.back().push_back(method.sub_graph ? next_local_id++ : global_id);
      }
    }
    
    const int sequence_length = group_ids.size();
    AdjList<int> adj_list(data_length);
    int j = 0;
    for (int i = 0; i < data_length;) {
        int next = i + 1;
        while (next < data_length && mv[next] == mv[i]) {
            ++next;
        }

        int start, end;
        if (method.start_fix && j == 0) {
            start = j;
            end = j;
        } else if (method.end_fix && j == sequence_length - 1) {
            start = j;
            end = j;
        } else {
            start = std::clamp(j - half_band, 0, sequence_length - 1);
            end = std::clamp(j + half_band, 0, sequence_length - 1);
        }

        size_t count = 0;
        for (int k = start; k <= end; ++k) {
            count += group_ids[k].size();
        }
        auto &candidates = adj_list[i];
        candidates.reserve(count);
        for (int k = start; k <= end; ++k) {
          candidates.insert(candidates.end(), group_ids[k].begin(), group_ids[k].end());
        }

        if (!method.sub_graph) {
            std::sort(adj_list[i].begin(), adj_list[i].end());
            adj_list[i].erase(std::unique(adj_list[i].begin(), adj_list[i].end()), adj_list[i].end());
        }

        // Reuse the computed candidates for the rest of this segment.
        for (int t = i + 1; t < next; ++t) {
            adj_list[t] = adj_list[i];
        }

        i = next;
        ++j;
    }
    return adj_list;
}


std::vector<Real> StepFitHMMGMM::likelihood(const std::vector<std::vector<Real>> &datas,
                                            const std::vector<std::vector<int>> &mvs, const HMMMethod &method,
                                            const int max_band) {
    std::vector<HMMModel> refs;
    std::vector<AdjList<int>> adj_lists;
    for (int i = 0; i < datas.size(); ++i) {
        if (method.sub_graph) {
            refs.emplace_back(this->generateRefGraph(mvs[i], method.start_fix));
        }
        adj_lists.push_back(generateRefBand(mvs[i], max_band, method));
    }
    std::vector<Real> res = _hmm_solver.likelihood(refs, datas, _data_dim, method, adj_lists);
    return res;
}
