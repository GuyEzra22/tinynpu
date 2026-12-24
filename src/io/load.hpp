#pragma once
#include "common/tensor.hpp"
#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>

namespace tnpu {
    
    Tensor load_f32(const std::string& path, const std::vector<std::size_t>& shape);
    std::vector<std::uint8_t> load_u8(const std::string& path);
}

