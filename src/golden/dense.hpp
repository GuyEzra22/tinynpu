#pragma once
#include "common/tensor.hpp"

namespace tnpu{

    enum class Activation{
        ReLU,
        None
    };

    Tensor dense_f32(const Tensor& w, const Tensor& x, const Tensor& b, Activation act);
    std::size_t argmax(const Tensor& v);
}