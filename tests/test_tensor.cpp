#include <gtest/gtest.h>
#include <stdexcept>
#include "common/tensor.hpp"

TEST(DType, BytesPerElement) {
    // one EXPECT_EQ per dtype: F32, I32, I8
    // pattern: EXPECT_EQ(what your function returns, what it should return);
    EXPECT_EQ(tnpu::getBytes(tnpu::DType::F32), 4);
    EXPECT_EQ(tnpu::getBytes(tnpu::DType::I32), 4);
    EXPECT_EQ(tnpu::getBytes(tnpu::DType::I8), 1);
}

TEST(DType, Names) {
    // one EXPECT_EQ per dtype, comparing to "f32", "i32", "i8"
    EXPECT_EQ(tnpu::getName(tnpu::DType::F32), "f32");
    EXPECT_EQ(tnpu::getName(tnpu::DType::I32), "i32");
    EXPECT_EQ(tnpu::getName(tnpu::DType::I8), "i8");
}

TEST(DType, UnknownDTypeThrows) {
    // both functions, given static_cast<DType>(99),
    // should throw std::invalid_argument -> use EXPECT_THROW

    EXPECT_THROW(tnpu::getBytes(static_cast<tnpu::DType>(99)), std::invalid_argument);
    EXPECT_THROW(tnpu::getName(static_cast<tnpu::DType>(99)), std::invalid_argument);
}