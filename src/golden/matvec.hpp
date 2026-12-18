#pragma once
#include "common/tensor.hpp"

namespace tnpu{

    Tensor matvec_f32(const Tensor& w, const Tensor& x);
    Tensor matvec_i8(const Tensor& w, const Tensor& x);
}