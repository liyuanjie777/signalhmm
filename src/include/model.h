#pragma once
#include "variable.h"
#include <vector>

class EmissionModel
{
public:
    virtual ~EmissionModel(){};
    virtual void emission(const Real* obs, Real* log_probs, int num) const = 0;
    virtual void score(const Real* obs, Real* distance, int num) const = 0;
    virtual void update() = 0;
    virtual Real coverage() = 0;
    virtual void setCoverage(const Real val) = 0;
    virtual void disable(const Real coverage) = 0;
    virtual void accumulate(const Real* x, const Real* gamma, int n) = 0;
    virtual void setValues(const Real* values, int n) = 0;
    virtual std::vector<Real> save() = 0;
};
using EmissionList = std::vector<EmissionModel*>;



