#include <gtest/gtest.h>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include "common/tensor.hpp"
#include "test_helper.hpp"

// ---------- DType ----------

TEST(DType, BytesPerElement) {
    EXPECT_EQ(tnpu::bytesPerElement(tnpu::DType::F32), 4u);
    EXPECT_EQ(tnpu::bytesPerElement(tnpu::DType::I32), 4u);
    EXPECT_EQ(tnpu::bytesPerElement(tnpu::DType::I8), 1u);
}

TEST(DType, Names) {
    EXPECT_EQ(tnpu::dtypeName(tnpu::DType::F32), "f32");
    EXPECT_EQ(tnpu::dtypeName(tnpu::DType::I32), "i32");
    EXPECT_EQ(tnpu::dtypeName(tnpu::DType::I8), "i8");
}

TEST(DType, UnknownDTypeThrows) {
    // 99 is not a real DType
    EXPECT_THROW(tnpu::bytesPerElement(static_cast<tnpu::DType>(99)), std::invalid_argument);
    EXPECT_THROW(tnpu::dtypeName(static_cast<tnpu::DType>(99)), std::invalid_argument);
}

// ---------- Tensor ----------

TEST(Tensor, StoresItsType) {
    tnpu::Tensor f32({2,3}, tnpu::DType::F32);
    tnpu::Tensor i32({2,3}, tnpu::DType::I32);
    tnpu::Tensor i8({2,3}, tnpu::DType::I8);

    EXPECT_EQ(f32.dtype(), tnpu::DType::F32);
    EXPECT_EQ(i32.dtype(), tnpu::DType::I32);
    EXPECT_EQ(i8.dtype(), tnpu::DType::I8);
}

TEST(Tensor, StoresItsShape) {
    tnpu::Tensor t({5,7}, tnpu::DType::F32);
    std::vector<std::size_t> expected = {5, 7};

    EXPECT_EQ(t.shape(), expected);
}

TEST(Tensor, Rank) {
    tnpu::Tensor vec({4}, tnpu::DType::F32);
    tnpu::Tensor mat({5,7}, tnpu::DType::F32);
    tnpu::Tensor cube({2,3,4}, tnpu::DType::F32);

    EXPECT_EQ(vec.rank(), 1u);
    EXPECT_EQ(mat.rank(), 2u);
    EXPECT_EQ(cube.rank(), 3u);
}

TEST(Tensor, NumElements) {
    tnpu::Tensor one({1}, tnpu::DType::F32);
    tnpu::Tensor mat({5,7}, tnpu::DType::F32);
    tnpu::Tensor cube({2,3,4}, tnpu::DType::F32);

    EXPECT_EQ(one.numElements(), 1u);
    EXPECT_EQ(mat.numElements(), 35u);
    EXPECT_EQ(cube.numElements(), 24u);
}

TEST(Tensor, Dim) {
    tnpu::Tensor t({5,7}, tnpu::DType::F32);

    EXPECT_EQ(t.dim(0), 5u);
    EXPECT_EQ(t.dim(1), 7u);
}

TEST(Tensor, DimPastLastAxisThrows) {
    tnpu::Tensor t({5,7}, tnpu::DType::F32);

    EXPECT_THROW(t.dim(2), std::out_of_range);
}

TEST(Tensor, ByteSize) {
    tnpu::Tensor f32({5,7}, tnpu::DType::F32);
    tnpu::Tensor i32({5,7}, tnpu::DType::I32);
    tnpu::Tensor i8({5,7}, tnpu::DType::I8);

    EXPECT_EQ(f32.byteSize(), 140u);
    EXPECT_EQ(i32.byteSize(), 140u);
    EXPECT_EQ(i8.byteSize(), 35u);
}

TEST(Tensor, EmptyShapeThrows) {
    std::vector<std::size_t> empty;

    EXPECT_THROW(tnpu::Tensor(empty, tnpu::DType::F32), std::invalid_argument);
}

TEST(Tensor, ZeroDimThrows) {
    EXPECT_THROW(tnpu::Tensor({0,3}, tnpu::DType::F32), std::invalid_argument);
    EXPECT_THROW(tnpu::Tensor({2,0}, tnpu::DType::F32), std::invalid_argument);
    EXPECT_THROW(tnpu::Tensor({2,3,0}, tnpu::DType::F32), std::invalid_argument);
}

TEST(Tensor, UnknownDTypeThrows) {
    EXPECT_THROW(tnpu::Tensor({2,3}, static_cast<tnpu::DType>(99)), std::invalid_argument);
}

// ---------- Element access ----------

TEST(TensorElement, StartsAtZero) {
    tnpu::Tensor f32({2,3}, tnpu::DType::F32);
    tnpu::Tensor i32({2,3}, tnpu::DType::I32);
    tnpu::Tensor i8({2,3}, tnpu::DType::I8);

    for (std::size_t i = 0; i < 6; i++) {
        EXPECT_FLOAT_EQ(f32.element_F32(i), 0.0f);
        EXPECT_EQ(i32.element_I32(i), 0);
        EXPECT_EQ(i8.element_I8(i), 0);
    }
}

TEST(TensorElement, WriteThenRead) {
    tnpu::Tensor f32({2,3}, tnpu::DType::F32);
    tnpu::Tensor i32({2,3}, tnpu::DType::I32);
    tnpu::Tensor i8({2,3}, tnpu::DType::I8);

    f32.element_F32(4) = 3.5f;
    i32.element_I32(4) = 100000;
    i8.element_I8(4) = -7;

    EXPECT_FLOAT_EQ(f32.element_F32(4), 3.5f);
    EXPECT_EQ(i32.element_I32(4), 100000);
    EXPECT_EQ(i8.element_I8(4), -7);
}

TEST(TensorElement, I8MinAndMax) {
    tnpu::Tensor t = make_i8({2}, {-128, 127});

    EXPECT_EQ(t.element_I8(0), -128);
    EXPECT_EQ(t.element_I8(1), 127);
}

TEST(TensorElement, WriteChangesOnlyThatPosition) {
    tnpu::Tensor t({2,3}, tnpu::DType::I32);
    t.element_I32(2) = 9;

    for (std::size_t i = 0; i < 6; i++) {
        if (i != 2) {
            EXPECT_EQ(t.element_I32(i), 0);
        }
    }
}

TEST(TensorElement, ConstTensorCanRead) {
    const tnpu::Tensor f32 = make_f32({2}, {1.5f, 2.5f});
    const tnpu::Tensor i8 = make_i8({2}, {5, -5});

    EXPECT_FLOAT_EQ(f32.element_F32(1), 2.5f);
    EXPECT_EQ(i8.element_I8(1), -5);
}

TEST(TensorElement, WrongTypeThrows) {
    tnpu::Tensor f32({2,3}, tnpu::DType::F32);
    tnpu::Tensor i32({2,3}, tnpu::DType::I32);
    tnpu::Tensor i8({2,3}, tnpu::DType::I8);
    const tnpu::Tensor constF32({2,3}, tnpu::DType::F32);

    EXPECT_THROW(f32.element_I8(0), std::logic_error);
    EXPECT_THROW(f32.element_I32(0), std::logic_error);
    EXPECT_THROW(i32.element_F32(0), std::logic_error);
    EXPECT_THROW(i32.element_I8(0), std::logic_error);
    EXPECT_THROW(i8.element_F32(0), std::logic_error);
    EXPECT_THROW(i8.element_I32(0), std::logic_error);
    EXPECT_THROW(constF32.element_I8(0), std::logic_error);
}

TEST(TensorElement, PositionPastEndThrows) {
    // 2x3 = 6 elements, so 5 is the last valid position
    tnpu::Tensor t({2,3}, tnpu::DType::F32);
    const tnpu::Tensor c({2,3}, tnpu::DType::F32);

    EXPECT_NO_THROW(t.element_F32(5));
    EXPECT_THROW(t.element_F32(6), std::out_of_range);
    EXPECT_THROW(c.element_F32(6), std::out_of_range);
}

// ---------- position(row, col) ----------
// 2x3 is not square on purpose, so mixing up rows and cols shows up

TEST(TensorPosition, RowMajorOrder) {
    // [0 1 2]
    // [3 4 5]
    tnpu::Tensor t({2,3}, tnpu::DType::F32);

    EXPECT_EQ(t.position(0, 0), 0u);
    EXPECT_EQ(t.position(0, 2), 2u);
    EXPECT_EQ(t.position(1, 0), 3u);
    EXPECT_EQ(t.position(1, 2), 5u);
}

TEST(TensorPosition, FlippedShape) {
    // [0 1]
    // [2 3]
    // [4 5]
    tnpu::Tensor t({3,2}, tnpu::DType::F32);

    EXPECT_EQ(t.position(1, 0), 2u);
    EXPECT_EQ(t.position(2, 1), 5u);
}

TEST(TensorPosition, SingleRowAndSingleCol) {
    tnpu::Tensor row({1,5}, tnpu::DType::F32);
    tnpu::Tensor col({5,1}, tnpu::DType::F32);

    EXPECT_EQ(row.position(0, 4), 4u);
    EXPECT_EQ(col.position(4, 0), 4u);
}

TEST(TensorPosition, WorksWithElementAccess) {
    tnpu::Tensor t = make_f32({2,3}, {1, 2, 3, 4, 5, 6});

    EXPECT_FLOAT_EQ(t.element_F32(t.position(0, 1)), 2.0f);
    EXPECT_FLOAT_EQ(t.element_F32(t.position(1, 2)), 6.0f);
}

TEST(TensorPosition, NotTwoDimensionalThrows) {
    tnpu::Tensor vec({6}, tnpu::DType::F32);
    tnpu::Tensor cube({2,3,4}, tnpu::DType::F32);

    EXPECT_THROW(vec.position(0, 0), std::logic_error);
    EXPECT_THROW(cube.position(0, 0), std::logic_error);
}

TEST(TensorPosition, RowPastEndThrows) {
    tnpu::Tensor t({2,3}, tnpu::DType::F32);

    EXPECT_THROW(t.position(2, 0), std::out_of_range);
}

TEST(TensorPosition, ColPastEndThrows) {
    // without this check (0, 3) would land on (1, 0)
    tnpu::Tensor t({2,3}, tnpu::DType::F32);

    EXPECT_THROW(t.position(0, 3), std::out_of_range);
}

// ---------- test_helper.hpp ----------

TEST(TestHelpers, MakeSetsTypeAndValues) {
    tnpu::Tensor f = make_f32({2,2}, {1, 2, 3, 4});
    tnpu::Tensor q = make_i8({2,2}, {10, 20, 30, 40});

    EXPECT_EQ(f.dtype(), tnpu::DType::F32);
    EXPECT_FLOAT_EQ(f.element_F32(3), 4.0f);
    EXPECT_EQ(q.dtype(), tnpu::DType::I8);
    EXPECT_EQ(q.element_I8(3), 40);
}

TEST(TestHelpers, WrongNumberOfValuesThrows) {
    EXPECT_THROW(make_f32({2,2}, {1, 2, 3}), std::invalid_argument);
    EXPECT_THROW(make_i8({2,2}, {1, 2, 3, 4, 5}), std::invalid_argument);
}

TEST(TestHelpers, I8ValueOutOfRangeThrows) {
    EXPECT_THROW(make_i8({1}, {128}), std::invalid_argument);
    EXPECT_THROW(make_i8({1}, {-129}), std::invalid_argument);
}
