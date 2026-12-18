#include "golden/matvec.hpp"
#include <vector>
#include <cstddef>
#include <stdexcept>
#include <string>

tnpu::Tensor tnpu::matvec_f32(const tnpu::Tensor& w, const tnpu::Tensor& x){

    if(w.dtype() != tnpu::DType::F32){
        throw std::invalid_argument("Type error: expected type " + tnpu::dtypeName(tnpu::DType::F32) + " and got " + tnpu::dtypeName(w.dtype()) + " instead");
    }

    if(x.dtype() != tnpu::DType::F32){
        throw std::invalid_argument("Type error: expected type " + tnpu::dtypeName(tnpu::DType::F32) + " and got " + tnpu::dtypeName(x.dtype()) + " instead");
    }

    if(w.rank() != 2){
        throw std::invalid_argument("matvec: w must be 2D, but has rank of " + std::to_string(w.rank()) + " instead");
    }

    if(x.rank() != 1){
        throw std::invalid_argument("matvec: x must be 1D, but has rank of " + std::to_string(x.rank()) + " instead");
    }

    if(w.dim(1) != x.dim(0)){
        throw std::invalid_argument("matvec: w has " + std::to_string(w.dim(1)) + " columns and x got " + std::to_string(x.dim(0)) + " elements");
    }

    tnpu::Tensor result({w.dim(0)}, tnpu::DType::F32);

    for(size_t rows = 0; rows < w.dim(0); rows++){
        float sum = 0;
        for(size_t k = 0; k < w.dim(1); k++){
            float wvalue = w.element_F32(w.position(rows,k));
            float xValue = x.element_F32(k);
            sum += wvalue*xValue;
        }
        result.element_F32(rows) = sum;
    }

    return result;
}

tnpu::Tensor tnpu::matvec_i8(const tnpu::Tensor& w, const tnpu::Tensor& x){

    if(w.dtype() != tnpu::DType::I8){
        throw std::invalid_argument("Type error: expected type " + tnpu::dtypeName(tnpu::DType::I8) + " and got " + tnpu::dtypeName(w.dtype()) + " instead");
    }

    if(x.dtype() != tnpu::DType::I8){
        throw std::invalid_argument("Type error: expected type " + tnpu::dtypeName(tnpu::DType::I8) + " and got " + tnpu::dtypeName(x.dtype()) + " instead");
    }

    if(w.rank() != 2){
        throw std::invalid_argument("matvec: w must be 2D, but has rank of " + std::to_string(w.rank()) + " instead");
    }

    if(x.rank() != 1){
        throw std::invalid_argument("matvec: x must be 1D, but has rank of " + std::to_string(x.rank()) + " instead");
    }

    if(w.dim(1) != x.dim(0)){
        throw std::invalid_argument("matvec: w has " + std::to_string(w.dim(1)) + " columns and x got " + std::to_string(x.dim(0)) + " elements");
    }

    tnpu::Tensor result({w.dim(0)}, tnpu::DType::I32);

    for(size_t rows = 0; rows < w.dim(0); rows++){
        int32_t sum = 0;
        for(size_t k = 0; k < w.dim(1); k++){
            int8_t wvalue = w.element_I8(w.position(rows,k));
            int8_t xValue = x.element_I8(k);
            sum += static_cast<int32_t>(wvalue)*xValue;
        }
        result.element_I32(rows) = sum;
    }

    return result;
}