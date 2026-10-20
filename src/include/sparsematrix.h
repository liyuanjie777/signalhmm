/*
*  Project: Signal Map
 *  Author:  Yuanjie Li
 *  Date:    2025-08-07
 *  License: MIT
 */

#pragma once
#include "variable.h"
#include <vector>

class MixMatrix {
public:
    MixMatrix(const int* x, const int* y, const int num, const int row, const int col, const Real init_val);
    MixMatrix(const AdjList<int>& adj_list, int col, Real init_val);
    MixMatrix(const MixMatrix& other);
    SparseVectorView get_row(const int i);
    void transpose();
    void set_values(const MixMatrix& src);
private:
    int _row;
    int _col;
    size_t _num;
    std::vector<Real> _val;
    // sparse matrix csr
    std::vector<int> _indices_csr;
    std::vector<int> _ptr_csr;
};
