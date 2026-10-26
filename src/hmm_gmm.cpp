#include "hmm_gmm.h"
#include "fileio.h"
#include "gaussianmixmodel1d.h"
#include "hmm.h"
#include "model.h"
#include "mymath.hpp"
#include "signalmath.hpp"
#include "sparsetransition.h"
#include "segment.h"
#include "cusum.hpp"
#include "json.hpp"
#include <fstream>
#include <string>
#include <iostream>
#include <iomanip>

void StepFitHMMGMM::clear()
{
    for (auto& pair : _kmer_map) {
        delete pair.second;
        pair.second = nullptr;
    }
    _kmer_map.clear();
    _group_state.clear();
    _id_to_base.clear();
}

void StepFitHMMGMM::loadModel(const std::string& fn_json) {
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
    //read emission model
    for (auto& [key, val] : data["emission"].items()) {
        const int peak = val["peak"];
        _data_dim = val["dim"];
        const bool frozen = val["frozen"];
        std::vector<Real> params = val["params"];
        GaussianMixModel1D* em = new GaussianMixModel1D(peak, frozen);
        if (params.size() > 0) {
            em->setValues(params.data(), params.size());
        }
        em->setCoverage(val.at("coverage").get<Real>());
        _kmer_map[key] = em;
    }
    // get group length
    _state_number = data["nodes"].size();
    int group_size = 0;
    for (auto& j_node : data["nodes"]) {
        const int parent_id = j_node["group_id"];
        const int id = j_node["id"];
        if (parent_id + 1 > group_size) {
            group_size = parent_id + 1;
        }
    }
    //set sequence map
    _group_state = std::vector<std::vector<int>>(group_size);
    // build node
    _id_to_base.assign(_state_number, '\0');
    std::vector<EmissionModel*> emissions(_state_number);
    for (auto& j_node : data["nodes"]) {
        const int id = j_node["id"];
        std::string kmer = j_node["kmer"];
        _id_to_base[id] = kmer[kmer.size() / 2];
        const int group_id = j_node["group_id"];
        _group_state[group_id].push_back(id);
        if (auto it = _kmer_map.find(kmer); it != _kmer_map.end()) {
            emissions[id] = it->second;
        }
    }

    for (auto& node_ids : _group_state) {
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
    auto& edges = data["links"];
    size_t num_edges = edges.size();
    coo_x.reserve(num_edges);
    coo_y.reserve(num_edges);
    coo_val.reserve(num_edges);
    for (auto& edge : edges) {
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

void StepFitHMMGMM::saveModel(const std::string& fn_json) const {
    std::ifstream input_file(_fn_src_json);
    nlohmann::json data;
    input_file >> data;
    input_file.close();

    nlohmann::json emission_table = nlohmann::json::object();
    for (auto const& [key, em_ptr] : _kmer_map) {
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

void StepFitHMMGMM::train(
    const std::string& fn_data,
    const int batch,
    const int max_iter,
    const int sampling,
    const HMMMethod& method,
    const int max_band)
{
    ReadsFile readsfile;
    readsfile.load(fn_data, false);
    Real resi = 0.0;
    Real prob_pre = 0.0;
    for (int iter = 0; iter < max_iter; ++iter) {
        int count = 0;
        std::vector<Read> tags = readsfile.readChunk(batch);
        while(tags.size() > 0) {
            std::vector<std::vector<Real>> datas;
            std::vector<std::vector<int>> mvs;
            std::vector<HMMModel> refs;
            std::vector<AdjList<int>> adj_lists;
            for (int i = 0; i < tags.size(); ++i) {
                datas.push_back(tags[i].data);
                std::vector<int> mv = tags[i].mv;
                mvs.push_back(mv);
                if (method.sub_graph) {
                    refs.emplace_back(this->generateRefGraph(mv, method.start_fix));
                }
                adj_lists.push_back(generateRefBand(mv, max_band, method));
            }
            _hmm_solver.EM_step(refs, datas, _data_dim, method, adj_lists);
            count++;
            tags = readsfile.readChunk(batch);
            if (sampling > 0 && count > sampling) {break;}
        }
        readsfile.reset();
        Real prob = _hmm_solver.update(method);
        prob /= static_cast<Real>(count * batch);
        resi = prob - prob_pre;
        prob_pre = prob;
        printf("Iter: %d, Prob: %.4f, Residual: %.6f\n", iter, prob, resi);
    }
}

void StepFitHMMGMM::infer(
    const std::string& fn_data,
    const int batch,
    const HMMMethod& method,
    const int beam,
    const std::string& fn_out) {
    for (const auto& [key, value] : _kmer_map) {
        if (key.find('S') != std::string::npos) {
            value->disable(200);
        }
    }
    std::fstream ofile(fn_out, std::ios::binary | std::ios::trunc | std::ios::out);
    ofile.close();
    ReadsFile readsfile;
    readsfile.load(fn_data, true);
    std::vector<Read> tags = readsfile.readChunk(batch);
    while(tags.size() > 0) {
        std::vector<std::vector<Real>> datas;
        std::vector<std::vector<int>> mvs;
        std::vector<AdjList<int>> adj_lists;
        for (auto tag : tags) {
            datas.push_back(tag.data);
            std::vector<int> mv = tag.mv;
            mvs.push_back(mv);
            adj_lists.push_back(generateRefBand(mv, beam, method));
        }
        _hmm_solver.infer(datas, _data_dim, mvs, adj_lists);
        for (int i = 0; i < mvs.size(); ++i) {
            tags[i].mv = mvs[i];
            const auto& path = mvs[i];

            size_t s_count = 0;
            size_t t_count = 0;
            for (size_t j = 0; j < path.size(); ++j) {
                if (j > 0 && path[j] == path[j - 1]) {
                    continue;
                }
                if (_id_to_base.at(path[j]) == 'S') {
                    ++s_count;
                }
                if (_id_to_base.at(path[j]) == 'T') {
                    ++t_count;
                }
            }
            std::cout << tags[i].uuid << "\tS: " << s_count << "\tT: " << t_count << std::endl;
        }
        readsfile.save(fn_out, tags);
        tags = readsfile.readChunk(batch);
        return;
    }
}

HMMModel StepFitHMMGMM::generateRefGraph(const std::vector<int>& mv, const bool start_fix) {
    HMMModel subgraph;
    // compute group id, or sequence id list
    std::vector<std::vector<int>> group_local_ids;
    group_local_ids.reserve(mv.size());
    for (int i = 0; i < mv.size(); ++i) {
        if (i > 0 && mv[i - 1] == mv[i]) {
            continue;
        }
        group_local_ids.push_back({});
        for (auto& j: _group_state[mv[i]]) {
            group_local_ids.back().push_back(subgraph.parent_id.size());
            subgraph.emissions.push_back(_hmm_model.emissions[j]);
            subgraph.parent_id.push_back(j);
        }
    }
    const int total_node = subgraph.emissions.size();
    AdjList<int> adj_lists;
    adj_lists.reserve(total_node);
    for (int i = 0; i < group_local_ids.size(); ++i) {
        for (auto& j: group_local_ids[i]) {
            adj_lists.push_back({j});
            if (j + 1 < total_node) {
                adj_lists.back().push_back(j + 1);
            }
            if (i < group_local_ids.size() - 1) {
                for (auto& k: group_local_ids[i + 1]) {
                    adj_lists.back().push_back(k);
                }
            }
            std::sort(adj_lists.back().begin(), adj_lists.back().end());
            adj_lists.back().erase(std::unique(adj_lists.back().begin(), adj_lists.back().end()), adj_lists.back().end());
        }
    }
    _hmm_model.transition.ref(adj_lists, subgraph.parent_id, subgraph.transition, subgraph.parent_edge);
    auto init_state = std::vector<Real>(total_node, NEGINF);
    if (start_fix) {
        const auto& starts = group_local_ids.front();
        const Real log_p = -std::log(static_cast<Real>(starts.size()));
        for (int state : starts) {
            init_state[state] = log_p;
        }
    } else {
        std::fill(init_state.begin(), init_state.end(), -std::log(static_cast<Real>(total_node)));
        for (int i = 0; i < init_state.size(); ++i) {
            init_state[i] = _hmm_model.initials.prob[subgraph.parent_id[i]];
        }
    }
    subgraph.initials = InitialState(init_state);
    return subgraph;
}

AdjList<int> StepFitHMMGMM::generateRefBand(const std::vector<int>& mv, const int max_band, const HMMMethod& method) {
    const int data_length = mv.size();
    const int half_band = max_band / 2;
    std::vector<std::vector<int>> group_ids;
    std::vector<int> parent;
    for (int i = 0; i < data_length; ++i) {
        if (i != 0 && mv[i] == mv[i - 1]) {
            continue;
        }
        group_ids.push_back({});
        for (int val: _group_state[mv[i]]) {
            group_ids.back().push_back(parent.size());
            parent.push_back(val);
        }
    }
    const int sequence_length = group_ids.size();
    AdjList<int> adj_list(data_length);
    int j = 0;
    for (int i = 0; i < data_length; ) {
        int next = i + 1;
        while (next < data_length && mv[next] == mv[i]) {
            ++next;
        }

        int start, end;
        if (method.start_fix && j == 0) {
            start = j;
            end = j;
        }
        else if (method.end_fix && j == sequence_length - 1) {
            start = j;
            end = j;
        }
        else {
            start = std::clamp(j - half_band, 0, sequence_length - 1);
            end = std::clamp(j + half_band, 0, sequence_length - 1);
        }

        size_t count = 0;
        for (int k = start; k <= end; ++k) {
            count += group_ids[k].size();
        }
        adj_list[i].reserve(count);
        for (int k = start; k <= end; ++k) {
            for (int val : group_ids[k]) {
                adj_list[i].push_back(method.sub_graph ? val : parent[val]);
            }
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


void StepFitHMMGMM::likelihood(
    const std::string& fn_data,
    const std::string& fn_out,
    const int batch,
    const int sampling,
    const HMMMethod& method,
    const int max_band) {
    ReadsFile readsfile;
    readsfile.load(fn_data, true);
    std::ofstream ofs(fn_out, std::ios::out);
    ofs << "uuid\tlength\tlikelihood\n";
    int count = 0;
    std::vector<Read> tags = readsfile.readChunk(batch);
    while(tags.size() > 0) {
        std::vector<std::vector<Real>> datas;
        std::vector<std::vector<int>> mvs;
        std::vector<HMMModel> refs;
        std::vector<AdjList<int>> adj_lists;
        for (int i = 0; i < tags.size(); ++i) {
            datas.push_back(tags[i].data);
            std::vector<int> mv = tags[i].mv;
            mvs.push_back(mv);
            if (method.sub_graph) {
                refs.emplace_back(this->generateRefGraph(mv, method.start_fix));
            }
            adj_lists.push_back(generateRefBand(mv, max_band, method));
        }
        std::vector<Real> res = _hmm_solver.likelihood(refs, datas, _data_dim, method, adj_lists);
        for (int i = 0; i < tags.size(); ++i) {
            ofs << tags[i].uuid << "\t" << tags[i].data.size() << "\t" << res[i] << std::endl;
        }
        count++;
        tags = readsfile.readChunk(batch);
        if (sampling > 0 && count > sampling) {
            break;
        }
    }
}
