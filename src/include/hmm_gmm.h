#include <vector>
#include "fileio.h"
#include "hmm.h"
#include "model.h"

class StepFitHMMGMM {
public:
    ~StepFitHMMGMM() { clear(); };
    void clear();
    void loadModel(const std::string &fn_json);
    void saveModel(const std::string &fn_json) const;
    void train(const std::string &fn_data, const int batch, const int max_iter, const int sampling,
               const HMMMethod &method, const int max_band);
    void infer(const std::string &fn_data, const int batch, const HMMMethod &method, const int beam,
               const std::string &fn_out);
    std::vector<Real> likelihood(const std::vector<std::vector<Real>> &datas, const std::vector<std::vector<int>> &mvs,
                                 const HMMMethod &method, const int max_band);

private:
    HMMModel generateRefGraph(const std::vector<int> &mv, const bool start_fix);
    AdjList<int> generateRefBand(const std::vector<int> &mv, const int max_band, const HMMMethod &method);
    int _state_number;
    int _data_dim;
    std::vector<std::vector<int>> _group_state;
    HMM _hmm_solver;
    HMMModel _hmm_model;
    std::unordered_map<std::string, EmissionModel *> _kmer_map;
    std::vector<char> _id_to_base;
    std::vector<int> _id_to_extend_id;
    std::string _fn_src_json;
    int _kmer_count = 9;
    std::string _alphabeta = "ACGT";
};
