#pragma once
// tensor.hpp: DType (the kinds of numbers we store) and Tensor (a box of numbers with a shape).
// Every other part of TinyNPU (golden models, simulator, compiler) passes data around as Tensors.
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace tnpu{

    // The kinds of numbers a Tensor can hold.
    //   F32: 32-bit float. Used for training and for the reference ("golden") math.
    //   I32: 32-bit int. Accumulators: int8 * int8 sums are added up here so they don't overflow.
    //   I8 : 8-bit int (-128..127). What the chip actually computes with after quantization.
    enum class DType{
        F32,
        I32,
        I8
    };

    // Size of ONE element of this type, in bytes (F32 = 4, I32 = 4, I8 = 1).
    // Not the size of a whole tensor: for that, use Tensor::byteSize().
    // Throws std::invalid_argument for a value that is not a real DType.
    std::size_t bytesPerElement(DType dtype);

    // Short lowercase name of the type: "f32", "i32" or "i8". Used in error messages and printing.
    // Throws std::invalid_argument for a value that is not a real DType.
    std::string dtypeName(DType dtype);

    // A multi-dimensional array of numbers, all of the same DType.
    //
    // Shape: one size per dimension. {4} is a vector of 4, {2, 3} is 2 rows x 3 columns.
    // Rank:  how many dimensions there are (shape().size()).
    //
    // Storage: all elements sit in ONE flat list, row by row ("row-major" order):
    //     [ a b c ]   is stored as   [ a b c d e f ]
    //     [ d e f ]                    0 1 2 3 4 5     <- "position" of each element
    // There are three storage vectors, one per DType, but only the one matching dtype_
    // is ever filled. The other two stay empty. This keeps each element typed
    // (no raw bytes and casting), at the cost of two unused, empty vectors.
    //
    // A new tensor is filled with zeros.
    class Tensor{

    public:
        // Builds a tensor of the given shape and type, with every element set to 0.
        // Throws std::invalid_argument if the shape is empty, any dimension is 0,
        // or the dtype is not a real DType.
        Tensor(std::vector<std::size_t> inShape, DType inDtype); 

        // ----- Information about the tensor (never changes after construction) -----
        const std::vector<std::size_t>& shape() const;   // e.g. {2, 3}
        DType dtype() const; 
        std::size_t rank() const;                        // number of dimensions, e.g. 2 for {2, 3}
        std::size_t numElements() const;                 // all dimensions multiplied, e.g. 6 for {2, 3}
        std::size_t dim(std::size_t axis) const;         // size of one dimension; throws std::out_of_range if axis >= rank()
        std::size_t byteSize() const;                    // numElements() * bytesPerElement(dtype)

        // ----- Element access by flat position (0 .. numElements()-1) -----
        // Use the function that matches the tensor's dtype: element_I8 for an I8 tensor, and so on.
        // Returns a reference, so you can both read and write:
        //     t.element_F32(4) = 3.5f;          // write
        //     float x = t.element_F32(4);       // read
        // The const versions are used automatically on a const Tensor, and only allow reading.
        // Throws std::logic_error if the function's type doesn't match dtype(),
        // and std::out_of_range if position >= numElements().
        const std::int8_t& element_I8(std::size_t position) const;
        std::int8_t& element_I8(std::size_t position);

        const std::int32_t& element_I32(std::size_t position) const;
        std::int32_t& element_I32(std::size_t position);

        const float& element_F32(std::size_t position) const;
        float& element_F32(std::size_t position);
        
        // ----- 2D helper -----
        // Turns (row, col) of a 2D tensor into its flat position, for use with element_*.
        //     t.element_F32(t.position(1, 2)) = 7.0f;
        // Throws std::logic_error if the tensor is not 2D (rank() != 2),
        // and std::out_of_range if row >= dim(0) or col >= dim(1).
        std::size_t position(std::size_t row, std::size_t col) const;
    
    private:
        std::vector<std::size_t> shape_;
        DType dtype_;
        std::vector<std::int8_t> i8_;      // filled only when dtype_ == I8
        std::vector<std::int32_t> i32_;    // filled only when dtype_ == I32
        std::vector<float> f32_;           // filled only when dtype_ == F32

        // Shared safety check for every element_* function: right type, and position inside the tensor.
        // Throws instead of letting a bad access read memory outside the vector.
        void checkAccess(DType dtype, std::size_t position) const;
    };
}