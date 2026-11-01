//
// Created by yuanjie on 10/17/26.
//

#ifndef SIGNALHMM_HMMGRAPH_H
#define SIGNALHMM_HMMGRAPH_H
#include "sparsetransition.h"
#include "variable.h"

struct HMMMethod {
    bool emission = true;
    bool shared_cov = false;
    bool transition = true;
    bool initial = true;
    bool start_fix = true;
    bool end_fix = true;
    bool sub_graph = false;
};

struct HMMModel {
    std::vector<EmissionModel *> emissions;
    SparseTransition transition;
    InitialState initials;
    std::vector<int> parent_id;
    std::vector<int> parent_edge;
};

#endif // SIGNALHMM_HMMGRAPH_H
