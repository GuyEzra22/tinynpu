#include "golden/dense.hpp"
#include "golden/matvec.hpp"
#include <vector>
#include <cstddef>
#include <stdexcept>
#include <string>

tnpu::Tensor tnpu::dense_f32(const tnpu::Tensor& w, const tnpu::Tensor& x, const tnpu::Tensor& b, tnpu::Activation act){

    tnpu::Tensor t = tnpu::matvec_f32(w,x);

    if(b.dtype() != tnpu::DType::F32){
        throw std::invalid_argument("dense_f32: b must be f32, got " + tnpu::dtypeName(b.dtype()));
    }

    if(b.rank() != 1){
        throw std::invalid_argument("dense_f32: b must be 1D, got rank " + std::to_string(b.rank()));
    }

    if(b.dim(0) != w.dim(0)){
        throw std::invalid_argument("dense_f32: b has " + std::to_string(b.dim(0)) + " values but w has " + std::to_string(w.dim(0)) + " rows (need one bias per row)");
    }

    
    for(std::size_t i = 0; i < t.dim(0); i++){
        t.element_F32(i) += b.element_F32(i);
    }

    if(act == tnpu::Activation::ReLU){
        for(std::size_t i = 0; i < t.dim(0); i++){
            if(t.element_F32(i) < 0){
                t.element_F32(i) = 0;
            }
        }
    }

    return t;
}

std::size_t tnpu::argmax(const Tensor& v){
    
    if(v.rank() != 1){
        throw std::invalid_argument("argmax: v must be 1D and got rank " + std::to_string(v.rank()));
    }

    if(v.dtype() != tnpu::DType::F32 && v.dtype() != tnpu::DType::I32){
        throw std::invalid_argument("argmax: v is expected to be " + tnpu::dtypeName(tnpu::DType::F32) + " or " + tnpu::dtypeName(tnpu::DType::I32) + " and got " + tnpu::dtypeName(v.dtype()) + " instead");
    }

    std::size_t maxPosition = 0;

    if(v.dtype() == tnpu::DType::F32){

        for(std::size_t i = 1; i < v.dim(0); i++){
            if(v.element_F32(i) > v.element_F32(maxPosition)){
                maxPosition = i;
            }
        }
    }
    else{
        for(std::size_t i = 1; i < v.dim(0); i++){
            if(v.element_I32(i) > v.element_I32(maxPosition)){
                maxPosition = i;
            }
        }
    }

    return maxPosition;
}


