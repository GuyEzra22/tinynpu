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
        throw std::invalid_argument("getName: unknown DType");
    }
}


tnpu::Tensor::Tensor(std::vector<std::size_t> shape, tnpu::DType dtype) : shape_(shape), dtype_(dtype){
    
    if(shape.empty()){
        throw std::invalid_argument("Tensor constructor: Invalid shape input, shape is empty");
    }
    
    std::size_t num_elements = 1;
    for(std::size_t i = 0; i < shape.size(); i++){
        if(shape[i] == 0){
            throw std::invalid_argument("Tensor constructor: Invalid dimension size at axis " + std::to_string(i));
        }
        num_elements*=shape[i];
    }
    

    switch (dtype)
    {
    case tnpu::DType::F32:
        f32_.assign(num_elements, 0);    
        break;

    case tnpu::DType::I32:
        i32_.assign(num_elements, 0);
        break;

    case tnpu::DType::I8:
        i8_.assign(num_elements, 0);
        break;

    default:
        throw std::invalid_argument("Tensor constructor: Invalid Dtype");
    }
} 

const std::vector<std::size_t>& tnpu::Tensor::getShape() const{
    return shape_;
}

tnpu::DType tnpu::Tensor::getDType() const{
    return dtype_;     
}

std::size_t tnpu::Tensor::getRank() const{
    return shape_.size();
}

std::size_t tnpu::Tensor::getNumEl() const{
    
    std::size_t num_elements = 1;
    for(std::size_t dim : shape_){
        num_elements*=dim;
    }
    return num_elements;
}

std::size_t tnpu::Tensor::getDim(std::size_t axis) const{
    if(axis >= getRank()){
        throw std::out_of_range("getDim: axis position is out of range");
    }
    return shape_[axis];
}

std::size_t tnpu::Tensor::getByteSize() const{
    return getBytes(dtype_)*getNumEl();
}