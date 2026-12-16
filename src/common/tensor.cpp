#include "tensor.hpp"
#include <stdexcept>

// ---------- Helpers for error messages (only visible inside this file) ----------
namespace {

    // {2, 3} -> "[2, 3]", so error messages can show the tensor's shape.
    std::string shapeToString(const std::vector<std::size_t>& shape){
        std::string text = "[";
        for(std::size_t i = 0; i < shape.size(); i++){
            if(i > 0){
                text += ", ";
            }
            text += std::to_string(shape[i]);
        }
        return text + "]";
    }

    // The number behind a DType, for reporting a bad value such as static_cast<DType>(99).
    std::string dtypeNumber(tnpu::DType dtype){
        return std::to_string(static_cast<int>(dtype));
    }
}

// ---------- DType helpers ----------

std::size_t tnpu::bytesPerElement(tnpu::DType dtype){

    switch (dtype)
    {
    case tnpu::DType::F32:
        return 4;
    case tnpu::DType::I32:
        return 4;
    case tnpu::DType::I8:
        return 1;
    default:
        // Only reachable with a forged value such as static_cast<DType>(99).
        throw std::invalid_argument("bytesPerElement: unknown DType value " + dtypeNumber(dtype)
                                    + " (expected F32, I32 or I8)");
    }
}

std::string tnpu::dtypeName(tnpu::DType dtype){

    switch (dtype)
    {
    case tnpu::DType::F32:
        return "f32";
    case tnpu::DType::I32:
        return "i32";
    case tnpu::DType::I8:
        return "i8";
    default:
        throw std::invalid_argument("dtypeName: unknown DType value " + dtypeNumber(dtype)
                                    + " (expected F32, I32 or I8)");
    }
}

// ---------- Tensor: construction ----------

tnpu::Tensor::Tensor(std::vector<std::size_t> inShape, tnpu::DType inDtype) : shape_(inShape), dtype_(inDtype){
    
    if(inShape.empty()){
        throw std::invalid_argument("Tensor: shape is empty; a tensor needs at least one dimension, e.g. {4} or {2, 3}");
    }
    
    // Check every dimension and count the elements in the same pass.
    // TODO: num_elements can overflow (wrap around) for huge shapes such as {2^63, 2}.
    //       Check before multiplying that the result still fits in std::size_t.
    std::size_t num_elements = 1;
    for(std::size_t i = 0; i < inShape.size(); i++){
        if(inShape[i] == 0){
            throw std::invalid_argument("Tensor: dimension at axis " + std::to_string(i) + " is 0 in shape "
                                        + shapeToString(inShape) + "; every dimension must be at least 1");
        }
        num_elements*=inShape[i];
    }
    
    // Fill ONLY the storage vector that matches the dtype, with zeros. The other two stay empty.
    switch (inDtype)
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
        throw std::invalid_argument("Tensor: unknown DType value " + dtypeNumber(inDtype)
                                    + " (expected F32, I32 or I8)");
    }
} 

// ---------- Tensor: information ----------

const std::vector<std::size_t>& tnpu::Tensor::shape() const{
    return shape_;   // returned by const reference: no copy, and the caller can't change it
}

tnpu::DType tnpu::Tensor::dtype() const{
    return dtype_;     
}

std::size_t tnpu::Tensor::rank() const{
    return shape_.size();
}

std::size_t tnpu::Tensor::numElements() const{
    // Recomputed each call. Cheap for small ranks; could be stored in the constructor if it ever matters.
    std::size_t num_elements = 1;
    for(std::size_t dim : shape_){
        num_elements*=dim;
    }
    return num_elements;
}

std::size_t tnpu::Tensor::dim(std::size_t axis) const{
    if(axis >= rank()){
        throw std::out_of_range("Tensor::dim: axis " + std::to_string(axis) + " is out of range for shape "
                                + shapeToString(shape_) + " (rank " + std::to_string(rank())
                                + ", valid axes 0 to " + std::to_string(rank() - 1) + ")");
    }
    return shape_[axis];
}

std::size_t tnpu::Tensor::byteSize() const{
    return bytesPerElement(dtype_)*numElements();
}

// ---------- Tensor: element access ----------

void tnpu::Tensor::checkAccess(tnpu::DType dtype, std::size_t position) const{
    
    // Type first: e.g. element_I32 on an I8 tensor would read i32_, which is empty.
    if(dtype != dtype_){
        throw std::logic_error("Tensor element access: asked for " + tnpu::dtypeName(dtype)
                               + " but this tensor holds " + tnpu::dtypeName(dtype_)
                               + " (shape " + shapeToString(shape_) + "); use element_"
                               + (dtype_ == tnpu::DType::I8 ? "I8" : dtype_ == tnpu::DType::I32 ? "I32" : "F32")
                               + " instead");
    }

    // Then range: positions go from 0 to numElements()-1.
    if(position >= tnpu::Tensor::numElements()){
        throw std::out_of_range("Tensor element access: position " + std::to_string(position)
                                + " is out of range for shape " + shapeToString(shape_) + " ("
                                + std::to_string(numElements()) + " elements, valid positions 0 to "
                                + std::to_string(numElements() - 1) + ")");
    }
}

// Each type has a const version (read-only, used on a const Tensor) and a non-const
// version (returns a writable reference). Both run the same check before touching the vector.

const std::int8_t& tnpu::Tensor::element_I8(std::size_t position) const{
    
    checkAccess(tnpu::DType::I8, position);

    return i8_[position];
}

std::int8_t& tnpu::Tensor::element_I8(std::size_t position){
    
    checkAccess(tnpu::DType::I8, position);
    return i8_[position];
}

const std::int32_t& tnpu::Tensor::element_I32(std::size_t position) const{
    
    checkAccess(tnpu::DType::I32, position);
    return i32_[position];
}

std::int32_t& tnpu::Tensor::element_I32(std::size_t position){
    
    checkAccess(tnpu::DType::I32, position);
    return i32_[position];
}

const float& tnpu::Tensor::element_F32(std::size_t position) const{
    
    checkAccess(tnpu::DType::F32, position);
    return f32_[position];
}

float& tnpu::Tensor::element_F32(std::size_t position){
    
    checkAccess(tnpu::DType::F32, position);
    return f32_[position];
}

// ---------- Tensor: 2D helper ----------

std::size_t tnpu::Tensor::position(std::size_t row, std::size_t col) const{

    // Row-major: slot = row * numCols + col.
    // Each full row before this one takes numCols slots, then move col steps into the row.
    // Example, 2x3: (1, 2) -> 1*3 + 2 = 5.

    if(rank() != 2){
        throw std::logic_error("Tensor::position: needs a 2D tensor, but shape " + shapeToString(shape_)
                               + " has rank " + std::to_string(rank()));
    }

    // Both checks matter: without the col check, (0, 3) on a 2x3 tensor would
    // quietly give slot 3, the first element of row 1, instead of an error.
    if(row >= dim(0)){
        throw std::out_of_range("Tensor::position: row " + std::to_string(row) + " is out of range for shape "
                                + shapeToString(shape_) + " (valid rows 0 to " + std::to_string(dim(0) - 1) + ")");
    }

    if(col >= dim(1)){
        throw std::out_of_range("Tensor::position: col " + std::to_string(col) + " is out of range for shape "
                                + shapeToString(shape_) + " (valid cols 0 to " + std::to_string(dim(1) - 1) + ")");
    }

    std::size_t slot = (row * dim(1)) + col;
    return slot;
}


