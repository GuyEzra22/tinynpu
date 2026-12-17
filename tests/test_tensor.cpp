#include <gtest/gtest.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>
#include "common/tensor.hpp"
#include "test_helper.hpp"

// Tests for src/common/tensor.hpp, grouped by what they cover:
//   DType            - the free functions bytesPerElement and dtypeName
//   Tensor           - construction and the information functions (shape, rank, dim, ...)
//   TensorElement    - reading and writing elements with element_I8 / element_I32 / element_F32
//   TensorPosition   - position(row, col), the 2D -> flat index helper
//   TensorErrors     - error messages carry the numbers needed to find the problem
//   TestHelpers      - make_f32 / make_i8 from test_helper.hpp
// Run one group with:  ./build/unit_tests --gtest_filter='TensorPosition*'
//
// Note: static_cast<tnpu::DType>(99) builds a fake DType that isn't F32, I32 or I8.
// It's the only way to reach the "unknown DType" error paths.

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
    EXPECT_THROW(tnpu::bytesPerElement(static_cast<tnpu::DType>(99)), std::invalid_argument);
    EXPECT_THROW(tnpu::dtypeName(static_cast<tnpu::DType>(99)), std::invalid_argument);
}

// ---------- Tensor: construction and information ----------

TEST(Tensor, StoresItsType) {
    tnpu::Tensor f32{{5,7}, tnpu::DType::F32};
    tnpu::Tensor i32{{5,7}, tnpu::DType::I32};
    tnpu::Tensor i8{{5,7}, tnpu::DType::I8};
    EXPECT_EQ(f32.dtype(), tnpu::DType::F32);
    EXPECT_EQ(i32.dtype(), tnpu::DType::I32);
    EXPECT_EQ(i8.dtype(), tnpu::DType::I8);
}

TEST(Tensor, StoresItsShape) {
    tnpu::Tensor t{{5,7}, tnpu::DType::F32};
    std::vector<std::size_t> expected = {5,7};
    EXPECT_EQ(t.shape(), expected);
}

TEST(Tensor, NumElementsIsProductOfDims){
    tnpu::Tensor t{{5,7}, tnpu::DType::F32};
    EXPECT_EQ(t.numElements(), 35u);
}

TEST(Tensor, DimReturnsSizeAtAxis){
    tnpu::Tensor t{{5,7}, tnpu::DType::F32};
    EXPECT_EQ(t.dim(0), 5u);
    EXPECT_EQ(t.dim(1), 7u);
}

TEST(Tensor, DimPastLastAxisThrows) {
    tnpu::Tensor t{{5,7}, tnpu::DType::F32};
    // Rank is 2, so the valid axes are 0 and 1. Axis 2 is the first bad one.
    EXPECT_THROW(t.dim(2), std::out_of_range);
    EXPECT_THROW(t.dim(100), std::out_of_range);
}

TEST(Tensor, RankIsNumberOfDims) {
    tnpu::Tensor vec{{4}, tnpu::DType::F32};
    tnpu::Tensor matrix{{5,7}, tnpu::DType::F32};
    tnpu::Tensor cube{{2,3,4}, tnpu::DType::F32};
    EXPECT_EQ(vec.rank(), 1u);
    EXPECT_EQ(matrix.rank(), 2u);
    EXPECT_EQ(cube.rank(), 3u);
}

TEST(Tensor, NumElementsWorksForAnyRank) {
    tnpu::Tensor single{{1}, tnpu::DType::I8};
    tnpu::Tensor vec{{4}, tnpu::DType::I8};
    tnpu::Tensor cube{{2,3,4}, tnpu::DType::I8};
    EXPECT_EQ(single.numElements(), 1u);
    EXPECT_EQ(vec.numElements(), 4u);
    EXPECT_EQ(cube.numElements(), 24u);
}

TEST(Tensor, ByteSizeDependsOnType) {
    // Same 35 elements each time, only the bytes per element change.
    tnpu::Tensor f32{{5,7}, tnpu::DType::F32};
    tnpu::Tensor i32{{5,7}, tnpu::DType::I32};
    tnpu::Tensor i8{{5,7}, tnpu::DType::I8};
    EXPECT_EQ(f32.byteSize(), 140u);
    EXPECT_EQ(i32.byteSize(), 140u);
    EXPECT_EQ(i8.byteSize(), 35u);
}

TEST(Tensor, EmptyShapeThrows) {
    std::vector<std::size_t> empty;
    EXPECT_THROW(tnpu::Tensor(empty, tnpu::DType::F32), std::invalid_argument);
}

TEST(Tensor, ZeroDimThrows) {
    // The zero can be at any axis: first, middle or last.
    EXPECT_THROW(tnpu::Tensor({0,3,4}, tnpu::DType::F32), std::invalid_argument);
    EXPECT_THROW(tnpu::Tensor({2,0,4}, tnpu::DType::F32), std::invalid_argument);
    EXPECT_THROW(tnpu::Tensor({2,3,0}, tnpu::DType::F32), std::invalid_argument);
}

TEST(Tensor, UnknownDTypeThrows) {
    EXPECT_THROW(tnpu::Tensor({2,3}, static_cast<tnpu::DType>(99)), std::invalid_argument);
}

// ---------- Element access ----------

TEST(TensorElement, StartsAtZero) {
    tnpu::Tensor i8{{2,3}, tnpu::DType::I8};
    tnpu::Tensor i32{{2,3}, tnpu::DType::I32};
    tnpu::Tensor f32{{2,3}, tnpu::DType::F32};
    for (std::size_t i = 0; i < 6; i++) {
        EXPECT_EQ(i8.element_I8(i), 0);
        EXPECT_EQ(i32.element_I32(i), 0);
        EXPECT_FLOAT_EQ(f32.element_F32(i), 0.0f);
    }
}

TEST(TensorElement, WriteThenReadI8) {
    tnpu::Tensor t{{2,3}, tnpu::DType::I8};
    t.element_I8(4) = -7;
    EXPECT_EQ(t.element_I8(4), -7);
}

TEST(TensorElement, WriteThenReadI32) {
    tnpu::Tensor t{{2,3}, tnpu::DType::I32};
    t.element_I32(4) = 100000;
    EXPECT_EQ(t.element_I32(4), 100000);
}

TEST(TensorElement, WriteThenReadF32) {
    tnpu::Tensor t{{2,3}, tnpu::DType::F32};
    t.element_F32(4) = 3.5f;
    EXPECT_FLOAT_EQ(t.element_F32(4), 3.5f);
}

TEST(TensorElement, I8HoldsItsFullRange) {
    // int8 goes from -128 to 127. Both ends must survive a write and a read.
    tnpu::Tensor t{{2}, tnpu::DType::I8};
    t.element_I8(0) = -128;
    t.element_I8(1) = 127;
    EXPECT_EQ(t.element_I8(0), -128);
    EXPECT_EQ(t.element_I8(1), 127);
}

TEST(TensorElement, WriteChangesOnlyThatPosition) {
    tnpu::Tensor t{{2,3}, tnpu::DType::I32};
    t.element_I32(2) = 9;
    for (std::size_t i = 0; i < 6; i++) {
        if (i != 2) {
            EXPECT_EQ(t.element_I32(i), 0) << "position " << i << " changed";
        }
    }
}

TEST(TensorElement, FirstAndLastPositionsWork) {
    tnpu::Tensor t{{2,3}, tnpu::DType::I32};
    t.element_I32(0) = 11;
    t.element_I32(5) = 55;
    EXPECT_EQ(t.element_I32(0), 11);
    EXPECT_EQ(t.element_I32(5), 55);
}

TEST(TensorElement, ReturnedReferenceWritesIntoTensor) {
    // Keeping the reference and writing through it later must change the tensor.
    tnpu::Tensor t{{2,3}, tnpu::DType::F32};
    float& ref = t.element_F32(1);
    ref = 2.25f;
    EXPECT_FLOAT_EQ(t.element_F32(1), 2.25f);
}

TEST(TensorElement, ConstTensorCanRead) {
    tnpu::Tensor t{{2,3}, tnpu::DType::I8};
    t.element_I8(3) = 42;
    const tnpu::Tensor& c = t;   // read-only view: uses the const versions
    EXPECT_EQ(c.element_I8(3), 42);
}

TEST(TensorElement, ConstTensorReadsEveryType) {
    tnpu::Tensor i32{{2}, tnpu::DType::I32};
    tnpu::Tensor f32{{2}, tnpu::DType::F32};
    i32.element_I32(1) = -5;
    f32.element_F32(1) = 1.5f;
    const tnpu::Tensor& ci32 = i32;
    const tnpu::Tensor& cf32 = f32;
    EXPECT_EQ(ci32.element_I32(1), -5);
    EXPECT_FLOAT_EQ(cf32.element_F32(1), 1.5f);
}

TEST(TensorElement, WrongTypeThrows) {
    tnpu::Tensor i8{{2,3}, tnpu::DType::I8};
    tnpu::Tensor i32{{2,3}, tnpu::DType::I32};
    tnpu::Tensor f32{{2,3}, tnpu::DType::F32};
    EXPECT_THROW(i8.element_I32(0), std::logic_error);
    EXPECT_THROW(i8.element_F32(0), std::logic_error);
    EXPECT_THROW(i32.element_I8(0), std::logic_error);
    EXPECT_THROW(i32.element_F32(0), std::logic_error);
    EXPECT_THROW(f32.element_I8(0), std::logic_error);
    EXPECT_THROW(f32.element_I32(0), std::logic_error);
}

TEST(TensorElement, WrongTypeThrowsOnConstTensor) {
    const tnpu::Tensor t{{2,3}, tnpu::DType::F32};
    EXPECT_THROW(t.element_I8(0), std::logic_error);
    EXPECT_THROW(t.element_I32(0), std::logic_error);
}

TEST(TensorElement, PositionPastEndThrows) {
    // 2x3 has 6 elements, so 5 is the last valid position and 6 is the first bad one.
    tnpu::Tensor i8{{2,3}, tnpu::DType::I8};
    tnpu::Tensor i32{{2,3}, tnpu::DType::I32};
    tnpu::Tensor f32{{2,3}, tnpu::DType::F32};
    EXPECT_THROW(i8.element_I8(6), std::out_of_range);
    EXPECT_THROW(i32.element_I32(6), std::out_of_range);
    EXPECT_THROW(f32.element_F32(6), std::out_of_range);
    EXPECT_THROW(f32.element_F32(1000), std::out_of_range);
}

TEST(TensorElement, PositionPastEndThrowsOnConstTensor) {
    const tnpu::Tensor i8{{2,3}, tnpu::DType::I8};
    const tnpu::Tensor i32{{2,3}, tnpu::DType::I32};
    const tnpu::Tensor f32{{2,3}, tnpu::DType::F32};
    EXPECT_THROW(i8.element_I8(6), std::out_of_range);
    EXPECT_THROW(i32.element_I32(6), std::out_of_range);
    EXPECT_THROW(f32.element_F32(6), std::out_of_range);
}

// ---------- position(row, col): 2D index -> flat slot (row-major) ----------
// Most tests use a 2x3 tensor. It is NOT square on purpose: if the code mixed up
// rows and columns (used dim(0) where it needs dim(1)), a square shape would hide it.
//
//   2x3 tensor        flat slots in memory
//   [ a b c ]   ->    [ a b c d e f ]
//   [ d e f ]           0 1 2 3 4 5

TEST(TensorPosition, FirstElementIsSlotZero) {
    tnpu::Tensor t{{2,3}, tnpu::DType::F32};
    EXPECT_EQ(t.position(0, 0), 0u);
}

TEST(TensorPosition, MovingOneColumnMovesOneSlot) {
    tnpu::Tensor t{{2,3}, tnpu::DType::F32};
    EXPECT_EQ(t.position(0, 1), 1u);
    EXPECT_EQ(t.position(0, 2), 2u);
}

TEST(TensorPosition, MovingOneRowSkipsAWholeRow) {
    // One row down = jump over all 3 columns of the row above.
    tnpu::Tensor t{{2,3}, tnpu::DType::F32};
    EXPECT_EQ(t.position(1, 0), 3u);
    EXPECT_EQ(t.position(1, 2), 5u);
}

TEST(TensorPosition, UsesColumnCountNotRowCount) {
    // 3x2 is the 2x3 shape flipped. Row 1 now starts at slot 2, not 3.
    tnpu::Tensor t{{3,2}, tnpu::DType::F32};
    EXPECT_EQ(t.position(1, 0), 2u);
    EXPECT_EQ(t.position(2, 1), 5u);
}

TEST(TensorPosition, LastElementIsLastSlot) {
    tnpu::Tensor t{{4,5}, tnpu::DType::I32};
    EXPECT_EQ(t.position(3, 4), t.numElements() - 1);
}

TEST(TensorPosition, EveryCellGetsItsOwnSlotInOrder) {
    // Walking row by row, column by column must visit slots 0, 1, 2, ... with no gaps or repeats.
    tnpu::Tensor t{{3,4}, tnpu::DType::I8};
    std::size_t expected = 0;
    for (std::size_t r = 0; r < 3; r++) {
        for (std::size_t c = 0; c < 4; c++) {
            EXPECT_EQ(t.position(r, c), expected) << "at row " << r << ", col " << c;
            expected++;
        }
    }
}

TEST(TensorPosition, SingleRowAndSingleColumnShapes) {
    tnpu::Tensor oneRow{{1,5}, tnpu::DType::F32};
    tnpu::Tensor oneCol{{5,1}, tnpu::DType::F32};
    EXPECT_EQ(oneRow.position(0, 4), 4u);
    EXPECT_EQ(oneCol.position(4, 0), 4u);
}

TEST(TensorPosition, WorksWithElementAccess) {
    // The real use: write a cell by (row, col), then find it at the expected flat slot.
    tnpu::Tensor t{{2,3}, tnpu::DType::I32};
    t.element_I32(t.position(1, 2)) = 77;
    EXPECT_EQ(t.element_I32(5), 77);
}

TEST(TensorPosition, WorksOnConstTensor) {
    const tnpu::Tensor t{{2,3}, tnpu::DType::F32};
    EXPECT_EQ(t.position(1, 1), 4u);
}

TEST(TensorPosition, NotTwoDimensionalThrows) {
    tnpu::Tensor vec{{6}, tnpu::DType::F32};
    tnpu::Tensor cube{{2,3,4}, tnpu::DType::F32};
    EXPECT_THROW(vec.position(0, 0), std::logic_error);
    EXPECT_THROW(cube.position(0, 0), std::logic_error);
}

TEST(TensorPosition, RowPastEndThrows) {
    // 2 rows -> valid rows are 0 and 1. Row 2 is the first bad one.
    tnpu::Tensor t{{2,3}, tnpu::DType::F32};
    EXPECT_THROW(t.position(2, 0), std::out_of_range);
    EXPECT_THROW(t.position(100, 0), std::out_of_range);
}

TEST(TensorPosition, ColPastEndThrows) {
    // 3 columns -> valid cols are 0, 1, 2. Col 3 is the first bad one.
    // Without this check, (0, 3) would quietly land on slot 3 = the start of row 1.
    tnpu::Tensor t{{2,3}, tnpu::DType::F32};
    EXPECT_THROW(t.position(0, 3), std::out_of_range);
    EXPECT_THROW(t.position(1, 3), std::out_of_range);
}

// ---------- Error messages ----------
// These check the message carries the useful numbers, not its exact wording,
// so rewording a message later won't break them.

namespace {
    // Runs the code, expects it to throw, and returns the exception's message.
    template <typename Exception, typename Code>
    std::string messageOf(Code code) {
        try {
            code();
        } catch (const Exception& e) {
            return e.what();
        }
        ADD_FAILURE() << "expected an exception, but nothing was thrown";
        return "";
    }

    bool contains(const std::string& text, const std::string& part) {
        return text.find(part) != std::string::npos;
    }
}

TEST(TensorErrors, ZeroDimMessageNamesAxisAndShape) {
    std::string msg = messageOf<std::invalid_argument>([] { tnpu::Tensor({2,0,4}, tnpu::DType::F32); });
    EXPECT_TRUE(contains(msg, "axis 1")) << msg;
    EXPECT_TRUE(contains(msg, "[2, 0, 4]")) << msg;
}

TEST(TensorErrors, WrongTypeMessageNamesBothTypes) {
    tnpu::Tensor t{{2,3}, tnpu::DType::I8};
    std::string msg = messageOf<std::logic_error>([&] { t.element_F32(0); });
    EXPECT_TRUE(contains(msg, "f32")) << msg;
    EXPECT_TRUE(contains(msg, "i8")) << msg;
}

TEST(TensorErrors, PositionPastEndMessageShowsValidRange) {
    tnpu::Tensor t{{2,3}, tnpu::DType::I32};
    std::string msg = messageOf<std::out_of_range>([&] { t.element_I32(6); });
    EXPECT_TRUE(contains(msg, "position 6")) << msg;
    EXPECT_TRUE(contains(msg, "0 to 5")) << msg;
}

TEST(TensorErrors, BadColMessageNamesColAndShape) {
    tnpu::Tensor t{{2,3}, tnpu::DType::F32};
    std::string msg = messageOf<std::out_of_range>([&] { t.position(0, 3); });
    EXPECT_TRUE(contains(msg, "col 3")) << msg;
    EXPECT_TRUE(contains(msg, "[2, 3]")) << msg;
}

TEST(TensorErrors, UnknownDTypeMessageShowsTheValue) {
    std::string msg = messageOf<std::invalid_argument>([] { tnpu::dtypeName(static_cast<tnpu::DType>(99)); });
    EXPECT_TRUE(contains(msg, "99")) << msg;
}

// ---------- Test helpers (test_helper.hpp) ----------

TEST(TestHelpers, MakeFillsValuesInRowMajorOrder) {
    // Values are given row by row, so the last value lands in the last cell.
    tnpu::Tensor f = make_f32({2,3}, {1, 2, 3, 4, 5, 6});
    tnpu::Tensor q = make_i8({2,2}, {10, 20, 30, 40});

    EXPECT_EQ(f.dtype(), tnpu::DType::F32);
    EXPECT_FLOAT_EQ(f.element_F32(f.position(0, 0)), 1.0f);
    EXPECT_FLOAT_EQ(f.element_F32(f.position(1, 2)), 6.0f);

    EXPECT_EQ(q.dtype(), tnpu::DType::I8);
    EXPECT_EQ(q.element_I8(q.position(0, 1)), 20);
    EXPECT_EQ(q.element_I8(q.position(1, 1)), 40);
}
