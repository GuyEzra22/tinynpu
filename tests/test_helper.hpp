#pragma once

#include <vector>
#include <cstddef>
#include <stdexcept>
#include "common/tensor.hpp"
#include <string>


inline tnpu::Tensor make_f32(const std::vector<std::size_t>& shape, const std::vector<float>& values){
    
    tnpu::Tensor t(shape, tnpu::DType::F32);
    
    if(values.size() != t.numElements()){
        throw std::invalid_argument("Values input error: expected " + std::to_string(t.numElements()) + " values but got " + std::to_string(values.size()) + " instead");
    }

    for(std::size_t i = 0; i < values.size(); i++){
        t.element_F32(i) = values[i];
    }

    return t;
}

inline tnpu::Tensor make_i8(const std::vector<std::size_t>& shape, const std::vector<int>& values){

    tnpu::Tensor t(shape, tnpu::DType::I8);

    if(values.size() != t.numElements()){
        throw std::invalid_argument("Values input error: expected " + std::to_string(t.numElements()) + " values but got " + std::to_string(values.size()) + " instead");
    }

    for(std::size_t i = 0; i < values.size(); i++){
        if(values[i] > 127 || values[i] < -128){
            throw std::invalid_argument("Value error: the value " + std::to_string(values[i]) + " is out of range for int8_t");
        }
        t.element_I8(i) = values[i];
    }

    return t;
}

