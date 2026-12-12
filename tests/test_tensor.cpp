#include <gtest/gtest.h>
#include <stdexcept>
#include "common/tensor.hpp"

TEST(DType, BytesPerElement) {
    EXPECT_EQ(tnpu::getBytes(tnpu::DType::F32), 4u);
    EXPECT_EQ(tnpu::getBytes(tnpu::DType::I32), 4u);
    EXPECT_EQ(tnpu::getBytes(tnpu::DType::I8), 1u);
}

TEST(DType, Names) {
    EXPECT_EQ(tnpu::getName(tnpu::DType::F32), "f32");
    EXPECT_EQ(tnpu::getName(tnpu::DType::I32), "i32");
    EXPECT_EQ(tnpu::getName(tnpu::DType::I8), "i8");
}

TEST(DType, UnknownDTypeThrows) {
    EXPECT_THROW(tnpu::getBytes(static_cast<tnpu::DType>(99)), std::invalid_argument);
    EXPECT_THROW(tnpu::getName(static_cast<tnpu::DType>(99)), std::invalid_argument);
}

TEST(Tensor, StoresItsType) {
    tnpu::Tensor t{{5,7}, tnpu::DType::F32};
    EXPECT_EQ(t.getDType(), tnpu::DType::F32);
}

TEST(Tensor, StoresItsShape) {
    tnpu::Tensor t{{5,7}, tnpu::DType::F32};
    std::vector<std::size_t> expected = {5,7};
    EXPECT_EQ(t.getShape(), expected);
}

