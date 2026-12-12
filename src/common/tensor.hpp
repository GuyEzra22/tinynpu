#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace tnpu{

    enum class DType{
        F32,
        I32,
        I8
    };

    std::size_t getBytes(DType dtype);
    std::string getName(DType dtype);

    class Tensor{

    public:
        Tensor(std::vector<std::size_t> shape, DType dtype); 
        const std::vector<std::size_t>& getShape() const; 
        DType getDType() const; 
        std::size_t getRank() const; 
        std::size_t getNumEl() const; 
        std::size_t getDim(std::size_t axis) const;
        std::size_t getByteSize() const;
    
    private:
        std::vector<std::size_t> shape_;
        DType dtype_;
        std::vector<std::int8_t> i8_;
        std::vector<std::int32_t> i32_;
        std::vector<float> f32_;
    };
}