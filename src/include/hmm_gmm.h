#include "fileio.h"
#include "hmm.h"
#include "model.h"
#include <vector>

class StepFitHMMGMM
{
public:
    ~StepFitHMMGMM() { clear(); };
    void clear();
    void loadModel(const std::string& fn_json);
    void saveModel(const std::string& fn_json_write) const;
    void train(
        const std::string& fn_data,
        const int batch,
        const int max_iter,
        const int sampling,
        const char* method,
        const int max_band,
        const bool subgraph);
    void infer(const std::string& fn_data, const int batch, const int max_band, const std::string& fn_out);

private:
    int _state_number;
    int _data_dim;
    std::vector<std::vector<int>> _split_state;
    HMM* _hmm_model = nullptr;
    SparseTransition* _transition = nullptr;
    std::vector<EmissionModel*> _emission;
    std::unordered_map<std::string, EmissionModel*> _kmer_map;
    std::vector<Real> _init_prob;
    std::string _fn_src_json;
};