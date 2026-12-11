#include "tensor.hpp"
#include <stdexcept>


std::size_t tnpu::getBytes(tnpu::DType dtype){

    switch (dtype)
    {
    case tnpu::DType::F32:
        return 4;
    case tnpu::DType::I32:
        return 4;
    case tnpu::DType::I8:
        return 1;
    default:
        throw std::invalid_argument("getBytes: unknown DType");
    }
}

std::string tnpu::getName(tnpu::DType dtype){

    switch (dtype)
    {
    case tnpu::DType::F32:
        return "f32";
    case tnpu::DType::I32:
        return "i32";
    case tnpu::DType::I8:
        return "i8";
    default:
        throw std::invalid_argument("getType: unknown DType");
    }
}