#pragma once
#include "common/tensor.hpp"
#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>

namespace tnpu {
    
    struct MnistModel
    {
        Tensor w1;
        Tensor b1;
        Tensor w2;
        Tensor b2;
    };
    
    MnistModel load_mnist_model(const std::string& dir);
    Tensor image_to_tensor(const std::vector<std::uint8_t>& pixels, std::size_t index);
    std::size_t predict(const MnistModel& model, const Tensor& image);

} 
