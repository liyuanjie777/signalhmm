#include "hmm_gmm.h"
#include "fileio.h"
#include "gaussianmixmodel.h"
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
    if (_transition != nullptr) {
        delete _transition;
        _transition = nullptr;
    }
    for (auto& pair : _kmer_map) {
        delete pair.second;
        pair.second = nullptr;
    }
    _kmer_map.clear();
    _split_state.clear();
    _emission.clear();
    _init_prob.clear();
    if (_hmm_model != nullptr)
    {
        delete _hmm_model;
        _hmm_model = nullptr;
    }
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
        std::vector<Real> params = val["params"];
        GaussianMixModel* em = new GaussianMixModel(peak, _data_dim);
        if (params.size() > 0) {
            em->setValues(params.data(), params.size());
        }
        _kmer_map[key] = em;
    }
    // get sequence length
    _state_number = data["nodes"].size();
    int sequence_length = 0;
    for (auto& j_node : data["nodes"]) {
        const int parent_id = j_node["parent_id"];
        const int id = j_node["id"];
        if (parent_id + 1 > sequence_length) {
            sequence_length = parent_id + 1;
        }
    }
    //set sequence map
    _split_state = std::vector<std::vector<int>>(sequence_length);
    // build node
    _emission.resize(_state_number);
    for (auto& j_node : data["nodes"]) {
        const int id = j_node["id"];
        std::string kmer = j_node["kmer"];
        const int parent_id = j_node["parent_id"];
        _split_state[parent_id].push_back(id);
        if (auto it = _kmer_map.find(kmer); it != _kmer_map.end()) {
            _emission[id] = it->second;
        }
    }

    _init_prob.assign(_state_number, 0.0);
    for (auto& node_ids : _split_state) {
        std::sort(node_ids.begin(), node_ids.end());
    }
    _transition = new SparseTransition();
    _hmm_model = new HMM(_emission, _transition, _init_prob);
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
    _transition->fill(coo_x.data(), coo_y.data(), coo_val.data(), coo_x.size(), _state_number);
    return;
}

void StepFitHMMGMM::saveModel(const std::string& fn_json_write) const {
    std::ifstream input_file(_fn_src_json);
    nlohmann::json data;
    input_file >> data;
    input_file.close();

    nlohmann::json emission_table = nlohmann::json::object();
    for (auto const& [key, em_ptr] : _kmer_map) {
        std::vector<Real> params = em_ptr->save();
        data["emission"][key]["params"] = params;
    }
    std::vector<int> coo_x(_transition->num_values());
    std::vector<int> coo_y(_transition->num_values());
    std::vector<Real> coo_val(_transition->num_values());
    _transition->save(coo_x.data(), coo_y.data(), coo_val.data());

    nlohmann::json links_array = nlohmann::json::array();
    for (size_t i = 0; i < coo_x.size(); ++i) {
        nlohmann::json j_edge;
        j_edge["source"] = coo_x[i];
        j_edge["target"] = coo_y[i];
        j_edge["prob"] = coo_val[i];
        links_array.push_back(j_edge);
    }
    data["links"] = links_array;

    std::ofstream output_file(fn_json_write);
    if (!output_file.is_open()) {
        std::cerr << "can not write *.json!" << std::endl;
    }
    output_file << std::setw(4) << data;
}

std::vector<int> cutsignal(const int data_length) {
    if (data_length <= 99) {
        return {};
    }
    int ref[] = {883, 460, 816, 195, 780, 49, 199, 796, 115, 460, 816, 192, 769, 4, 19, 76, 307, 204, 819, 204, 819, 207, 830, 251, 1007, 956, 753, 967, 796, 115, 460, 816, 192, 771, 12, 51, 204, 819, 207, 831, 252, 1011, 972, 817, 196, 787, 76, 307, 207, 831, 253, 1015, 988, 883, 460, 816, 192, 771, 12, 49, 199, 796, 115, 460, 816, 192, 769, 4, 19, 76, 307, 204, 819, 204, 818, 203, 815, 188, 753, 965, 790, 91, 367, 444, 753, 965, 790, 91, 367, 444, 753, 965, 790, 91, 367, 444, 753, 965, 790};
    const int skip = data_length / 99;
    std::vector<int> mv;
    for (int i = 0; i < data_length; ++i) {
        int j = i / skip;
        if (j >= 99) {
            j = 98;
        }
        if (i % skip == 0) {
            mv.push_back(ref[j]);
        }
        else {
            mv.push_back(mv.back());
        }
    }
    return mv;
}

void StepFitHMMGMM::train(
    const std::string& fn_data,
    const int batch,
    const int max_iter,
    const int sampling,
    const char* method,
    const int max_band,
    const bool subgraph)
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
            std::vector<std::vector<int>> refs;
            std::vector<std::vector<std::vector<int>>> adj_lists;
            for (int i = 0; i < tags.size(); ++i) {
                //if (tags[i].data.size() <= _state_number) {
                if (tags[i].data.size() <= 99) { //test in here
                    continue;
                }
                datas.push_back(tags[i].data);
                //std::vector<int> mv = tags[i].mv;
                std::vector<int> mv = cutsignal(tags[i].data.size()); // test in here
                mvs.push_back(mv);
                if (subgraph) {
                    refs.push_back({});
                    for (int j = 0; j < mv.size(); ++j) {
                        if (mv[j] < 0 || mv[j] >= _split_state.size()) {
                            continue;
                        }
                        if (j == 0) {
                            for (auto& val: _split_state[mv[j]]) {
                                refs.back().push_back(val);
                            }
                        }
                        else if (mv[j - 1] != mv[j]) {
                            for (auto& val: _split_state[mv[j]]) {
                                refs.back().push_back(val);
                            }
                        }
                    }
                }
                else {
                    mv = aggregate_segments(mv, _split_state.size());
                }
                const std::string& label_name = tags[i].chrom;
                // sequence length from mv should equals to the reference sequence
                adj_lists.push_back(compute_adj_list(_split_state, mv, max_band));
                count++;
            }
            if (subgraph) {
                _hmm_model->EM_step_ref(datas, refs, _data_dim, method, adj_lists);
            }
            else {
                _hmm_model->EM_step(datas, _data_dim, method, adj_lists);
            }
            tags = readsfile.readChunk(batch);
            if (sampling > 0 && count >= sampling) {break;}
        }
        readsfile.reset();
        const Real prob = _hmm_model->update(method);
        resi = prob - prob_pre;
        prob_pre = prob;
        printf("Iter: %d, Prob: %.4f, Residual: %.6f\n", iter, prob, resi);
    }
}

void StepFitHMMGMM::infer(const std::string& fn_data, const int batch, const int max_band, const std::string& fn_out) {
    std::vector<int> id2parent_id(_state_number, -1);
    for (int i = 0; i < _split_state.size(); ++i) {
        for (int j = 0; j < _split_state[i].size(); ++j) {
            id2parent_id[j] = _split_state[i][j];
        }
    }
    std::fstream ofile(fn_out, std::ios::binary | std::ios::trunc | std::ios::out);
    ofile.close();
    ReadsFile readsfile;
    readsfile.load(fn_data, false);
    std::vector<Read> tags = readsfile.readChunk(batch);
    while(tags.size() > 0) {
        std::vector<std::vector<Real>> datas;
        std::vector<std::vector<int>> mvs;
        std::vector<Real> distances;
        for (auto tag : tags) {
            datas.push_back(tag.data);
            std::vector<int> mv;
            mv.reserve(tag.data.size());
            mvs.push_back(mv);
        }
        _hmm_model->infer(datas, mvs, _data_dim, max_band);
        for (int i = 0; i < mvs.size(); ++i) {
            for (int j = 0; j < mvs[i].size(); ++j) {
                mvs[i][j] = id2parent_id[mvs[i][j]];
            }
            tags[i].mv = mvs[i];
        }
        readsfile.save(fn_out, tags);
        tags = readsfile.readChunk(batch);
        return;
    }
}
