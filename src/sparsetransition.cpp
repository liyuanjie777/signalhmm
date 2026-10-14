/*
 *  Project: Signal Map
 *  Author:  Yuanjie Li
 *  Date:    2025-08-07
 *  License: MIT
 */
#include "sparsetransition.h"
#include "mymath.hpp"
#include <algorithm>
Real SparseTransition::transition(const int i, const int j) const
{
    int start = ptr_csr[i];
    int end = ptr_csr[i + 1];
    Real res = 0;
    for (int col = start; col < end; ++col)
    {
        if (indices_csr[col] == j)
        {
            res = val_csr[col];
            break;
        }
    }
    return res;
}

SparseVectorView SparseTransition::get_row(const int i) {
    if (i >= dim_) {
        throw std::out_of_range("index out of range");
    }
    SparseVectorView result;
    result.data = &val_csr[ptr_csr[i]];
    result.indices = &indices_csr[ptr_csr[i]];
    result.size = ptr_csr[i + 1] - ptr_csr[i];
    return result;
}

SparseVectorView SparseTransition::get_col(const int j)
{
    if (j >= dim_) {
        throw std::out_of_range("index out of range");
    }
    SparseVectorView result;
    result.data = &val_csc[ptr_csc[j]];
    result.indices = &indices_csc[ptr_csc[j]];
    result.size = ptr_csc[j + 1] - ptr_csc[j];
    return result;
}

void SparseTransition::mulMV(const SparseVectorView& idata, Real* odata) const {
    std::fill_n(odata, dim_, -std::numeric_limits<Real>::infinity());
    for (int j = 0; j < idata.size; ++j) {
        const int col= idata.indices[j];
        const int start = ptr_csc[col];
        const int end = ptr_csc[col + 1];
        if (start == end) {
            continue;
        }
        for (int row = start; row < end; ++row) {
            const int i_dense = indices_csc[row];
            odata[i_dense] = logsumexp2x(odata[i_dense], val_csc[row] + idata.data[j]);
        }
    }
}
void SparseTransition::mulVM(const SparseVectorView& idata, Real* odata) const {
    std::fill_n(odata, dim_, -std::numeric_limits<Real>::infinity());
    for (int i = 0; i < idata.size; ++i) {
        const int row = idata.indices[i];
        const int start = ptr_csr[row];
        const int end = ptr_csr[row + 1];
        if (start == end) {
            continue;
        }
        for (int col = start; col < end; ++col) {
            const int j_dense = indices_csr[col];
            odata[j_dense] = logsumexp2x(odata[j_dense], val_csr[col] + idata.data[i]);
        }
    }
}

void SparseTransition::epsilon_M_step(const Real* idata, const int n) {
    for (size_t i = 0; i < num_; ++i) {
        std::vector<Real> tmp(n);
        for (size_t j = 0; j < n; ++j) {
            tmp[j] = idata[j * num_ + i];
        }
        cache_[i] = logsumexp2x(cache_[i], logsumexp(tmp.data(), n));
    }
}

void SparseTransition::epsilon_E_step(const SparseVectorView& alpha, const SparseVectorView& beta, Real* odata) const
{
    thread_local std::vector<Real> tmp;
    tmp.resize(num_);
    std::fill_n(tmp.begin(), tmp.size(), -std::numeric_limits<Real>::infinity());
    for (int i = 0;i < alpha.size; ++i) {
        const int i_dense = alpha.indices[i];
        const int start = ptr_csr[i_dense];
        const int end = ptr_csr[i_dense + 1];
        int pointer = start;
        for (int j = 0; j < beta.size; ++j) {
            const int j_dense = beta.indices[j];
            while ((pointer < end) && (indices_csr[pointer] < j_dense)) {
                pointer++;
            }
            if (pointer >= end) {
                break;
            }
            if (indices_csr[pointer] == j_dense) {
                tmp[pointer] = val_csr[pointer] + alpha.data[i] + beta.data[j];
            }
        }
    }
    log_normalize(tmp.data(), tmp.size());
    for (int i = 0; i < num_; ++i) {
        odata[i] = logsumexp2x(odata[i], tmp[i]);
    }
}

void SparseTransition::normalize()
{
    for (int i = 0; i < dim_; ++i)
    {
        const int start = ptr_csr[i];
        const int end = ptr_csr[i + 1];
        if (end - start > 0) {
            log_normalize(&val_csr[start], end - start);
        }
    }
    for (int i = 0; i < num_; ++i)
    {
        val_csc[csr_csc_map[i]] = val_csr[i];
    }
}

void SparseTransition::update() {
    for (size_t i = 0; i < num_; ++i) {
        val_csr[i] = cache_[i];
    }
    normalize();
    cache_.assign(num_, -std::numeric_limits<Real>::infinity());
}

void SparseTransition::ref(const std::vector<int> & ref, SparseTransition& out) const {
    // check input
    if (&out == this) {
        throw std::invalid_argument(
            "build_ref: output must not be the core transition"
        );
    }
    if (ref.empty()) {
        throw std::invalid_argument("build_ref: empty reference");
    }
    for (int s : ref) {
        if (s < 0 || s >= dim_) {
            throw std::out_of_range("build_ref: core state ID out of range");
        }
    }

    const int n = ref.size();
    const size_t max_edges = 2 * n - 1;
    const Real neg_inf = -std::numeric_limits<Real>::infinity();
    out.indices_csr.clear();
    out.val_csr.clear();
    out.parent_edge.clear();
    out.indices_csr.reserve(max_edges);
    out.val_csr.reserve(max_edges);
    out.parent_edge.reserve(max_edges);
    out.ptr_csr.resize(n + 1);

    auto find_edge = [&](int src, int dst) -> int {
        const auto first = indices_csr.begin() + ptr_csr[src];
        const auto last  = indices_csr.begin() + ptr_csr[src + 1];
        const auto it = std::lower_bound(first, last, dst);
        if (it == last || *it != dst) {
            return -1;
        }
        return static_cast<int>(it - indices_csr.begin());
    };

    auto append_edge = [&](int target_pos, int core_edge) {
        if (core_edge < 0) {
            return;
        }
        out.indices_csr.push_back(target_pos);
        out.val_csr.push_back(val_csr[core_edge]);
        out.parent_edge.push_back(core_edge);
    };
    for (int i = 0; i < n; ++i) {
        out.ptr_csr[i] = static_cast<int>(out.val_csr.size());
        append_edge(i, find_edge(ref[i], ref[i]));
        if (i + 1 < n) {
            append_edge(i + 1, find_edge(ref[i], ref[i + 1]));
        }
    }
    out.dim_ = n;
    out.num_ = static_cast<int>(out.val_csr.size());
    out.ptr_csr[n] = out.num_;
    out.ptr_csc.assign(n + 1, 0);
    for (int target : out.indices_csr) {
        ++out.ptr_csc[target + 1];
    }
    for (int j = 0; j < n; ++j) {
        out.ptr_csc[j + 1] += out.ptr_csc[j];
    }
    out.indices_csc.resize(out.num_);
    out.val_csc.resize(out.num_);
    out.csr_csc_map.resize(out.num_);
    for (int source = 0; source < n; ++source) {
        for (int e = out.ptr_csr[source];
             e < out.ptr_csr[source + 1]; ++e) {
            const int target = out.indices_csr[e];
            const int dst = out.ptr_csc[target]++;
            out.indices_csc[dst] = source;
            out.val_csc[dst] = out.val_csr[e];
            out.csr_csc_map[e] = dst;
        }
    }
    for (int j = n; j > 0; --j) {
        out.ptr_csc[j] = out.ptr_csc[j - 1];
    }
    out.ptr_csc[0] = 0;
    out.cache_.assign(out.num_, neg_inf);
    return;
}

void SparseTransition::merge(const SparseTransition &other) {
    for (int p : other.parent_edge) {
        if (p < 0 || p >= num_) {
            throw std::out_of_range("merge: invalid parent edge");
        }
    }
    const Real neg_inf = -std::numeric_limits<Real>::infinity();
    for (size_t e = 0; e < other.parent_edge.size(); ++e) {
        if (other.cache_[e] == neg_inf) {
            continue;
        }
        const int p = other.parent_edge[e];
        cache_[p] = logsumexp2x(cache_[p], other.cache_[e]);
    }
}

void SparseTransition::save(int* x, int* y, Real* val)
{
    int icol = 0;
    for (size_t i = 0; i < num_; ++i)
    {
        y[i] = indices_csr[i];
        val[i] = std::exp(val_csr[i]);
        while (i >= ptr_csr[icol + 1] && icol < dim_)
            icol++;
        x[i] = icol;
    }
}

void SparseTransition::fill(const int* x, const int* y, const Real* val, const int num, const int dim)
{
    dim_ = dim;
    num_ = num;
    val_csr.assign(num, 0);
    val_csc.assign(num, 0);
    indices_csr.assign(num, 0);
    indices_csc.assign(num, 0);
    csr_csc_map.assign(num, 0);
    ptr_csr.assign(dim + 1, 0);
    ptr_csc.assign(dim + 1, 0);
    cache_.assign(num, -std::numeric_limits<Real>::infinity());

    std::vector<int> idx(num);
    std::vector<int> x_sort(num);
    for (int i = 0; i < num; ++i) {
        idx[i] = i;
    }
    std::sort(idx.begin(), idx.end(),
        [&](size_t i, size_t j)
        {
            if (x[i] != x[j])
                return x[i] < x[j];
            return y[i] < y[j];
        });
    for (int i = 0; i < num; ++i) {
        val_csr[i] = std::log(val[idx[i]]);
        x_sort[i] = x[idx[i]];
        indices_csr[i] = y[idx[i]];
        ptr_csr[x[idx[i]] + 1]++;
    }
    for (int i = 0; i < dim; ++i) {
        ptr_csr[i + 1] += ptr_csr[i];
    }

    for (int i = 0; i < num; ++i) {
        idx[i] = i;
    }
    std::sort(idx.begin(), idx.end(),
        [&](size_t i, size_t j)
        {
            if (indices_csr[i] != indices_csr[j])
                return indices_csr[i] < indices_csr[j];
            return x_sort[i] < x_sort[j];
        });
    for (int i = 0; i < num; ++i)
    {
        val_csc[i] = val_csr[idx[i]];
        indices_csc[i] = x_sort[idx[i]];
        ptr_csc[indices_csr[idx[i]] + 1]++;
        csr_csc_map[idx[i]] = i;
    }
    for (int i = 0; i < dim; ++i) {
        ptr_csc[i + 1] += ptr_csc[i];
    }
    normalize();
}