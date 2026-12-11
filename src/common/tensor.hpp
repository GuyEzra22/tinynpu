#pragma once
#include <cstdint>
#include <cstddef>
#include <string>


namespace tnpu{

    enum class DType{
        F32,
        I32,
        I8
    };

    std::size_t getBytes(DType dtype);
    std::string getName(DType dtype);
}