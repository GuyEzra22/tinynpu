#include <gtest/gtest.h>
#include <stdexcept>
#include "golden/matvec.hpp"
#include "test_helper.hpp"

TEST(Matvec, SmallExample) {
    // [1 2 3]   [1]   [1+4+9   ]   [14]
    // [4 5 6] * [2] = [4+10+18 ] = [32]
    //           [3]
    tnpu::Tensor w = make_f32({2,3}, {1, 2, 3, 4, 5, 6});
    tnpu::Tensor x = make_f32({3}, {1, 2, 3});
    tnpu::Tensor y = tnpu::matvec_f32(w, x);

    EXPECT_FLOAT_EQ(y.element_F32(0), 14.0f);
    EXPECT_FLOAT_EQ(y.element_F32(1), 32.0f);
}

TEST(Matvec, ResultShapeIsRowsOfW) {
    tnpu::Tensor w = make_f32({4,2}, {1, 1, 1, 1, 1, 1, 1, 1});
    tnpu::Tensor x = make_f32({2}, {1, 1});
    tnpu::Tensor y = tnpu::matvec_f32(w, x);

    EXPECT_EQ(y.rank(), 1u);
    EXPECT_EQ(y.dim(0), 4u);
    EXPECT_EQ(y.dtype(), tnpu::DType::F32);
}

TEST(Matvec, IdentityKeepsX) {
    tnpu::Tensor w = make_f32({3,3}, {1, 0, 0,
                                      0, 1, 0,
                                      0, 0, 1});
    tnpu::Tensor x = make_f32({3}, {7, -2, 0.5f});
    tnpu::Tensor y = tnpu::matvec_f32(w, x);

    EXPECT_FLOAT_EQ(y.element_F32(0), 7.0f);
    EXPECT_FLOAT_EQ(y.element_F32(1), -2.0f);
    EXPECT_FLOAT_EQ(y.element_F32(2), 0.5f);
}

TEST(Matvec, NegativeValues) {
    tnpu::Tensor w = make_f32({1,2}, {-1, 2});
    tnpu::Tensor x = make_f32({2}, {3, -4});
    tnpu::Tensor y = tnpu::matvec_f32(w, x);

    EXPECT_FLOAT_EQ(y.element_F32(0), -11.0f);
}

TEST(Matvec, OneByOne) {
    tnpu::Tensor w = make_f32({1,1}, {3});
    tnpu::Tensor x = make_f32({1}, {5});
    tnpu::Tensor y = tnpu::matvec_f32(w, x);

    EXPECT_FLOAT_EQ(y.element_F32(0), 15.0f);
}

TEST(Matvec, WrongDTypeThrows) {
    tnpu::Tensor w = make_f32({2,2}, {1, 2, 3, 4});
    tnpu::Tensor x = make_f32({2}, {1, 2});
    tnpu::Tensor wI8 = make_i8({2,2}, {1, 2, 3, 4});
    tnpu::Tensor xI8 = make_i8({2}, {1, 2});

    EXPECT_THROW(tnpu::matvec_f32(wI8, x), std::invalid_argument);
    EXPECT_THROW(tnpu::matvec_f32(w, xI8), std::invalid_argument);
}

TEST(Matvec, WNot2DThrows) {
    tnpu::Tensor w = make_f32({4}, {1, 2, 3, 4});
    tnpu::Tensor x = make_f32({4}, {1, 2, 3, 4});

    EXPECT_THROW(tnpu::matvec_f32(w, x), std::invalid_argument);
}

TEST(Matvec, XNot1DThrows) {
    tnpu::Tensor w = make_f32({2,2}, {1, 2, 3, 4});
    tnpu::Tensor x = make_f32({2,1}, {1, 2});

    EXPECT_THROW(tnpu::matvec_f32(w, x), std::invalid_argument);
}

TEST(Matvec, SizeMismatchThrows) {
    // w has 3 columns, x has 2 elements
    tnpu::Tensor w = make_f32({2,3}, {1, 2, 3, 4, 5, 6});
    tnpu::Tensor x = make_f32({2}, {1, 2});

    EXPECT_THROW(tnpu::matvec_f32(w, x), std::invalid_argument);
}

// ---------- matvec_i8 ----------

TEST(MatvecI8, SmallExample) {
    // [1 2 3]   [1]   [14]
    // [4 5 6] * [2] = [32]
    //           [3]
    tnpu::Tensor w = make_i8({2,3}, {1, 2, 3, 4, 5, 6});
    tnpu::Tensor x = make_i8({3}, {1, 2, 3});
    tnpu::Tensor y = tnpu::matvec_i8(w, x);

    EXPECT_EQ(y.element_I32(0), 14);
    EXPECT_EQ(y.element_I32(1), 32);
}

TEST(MatvecI8, ResultIsI32WithOneValuePerRow) {
    tnpu::Tensor w = make_i8({3,2}, {1, 1, 1, 1, 1, 1});
    tnpu::Tensor x = make_i8({2}, {1, 1});
    tnpu::Tensor y = tnpu::matvec_i8(w, x);

    EXPECT_EQ(y.dtype(), tnpu::DType::I32);
    EXPECT_EQ(y.rank(), 1u);
    EXPECT_EQ(y.dim(0), 3u);
}

TEST(MatvecI8, BigSumsDontOverflow) {
    // 4 * 127 * 127 = 64516, way past int8 (127) and int16 (32767)
    tnpu::Tensor w = make_i8({1,4}, {127, 127, 127, 127});
    tnpu::Tensor x = make_i8({4}, {127, 127, 127, 127});
    tnpu::Tensor y = tnpu::matvec_i8(w, x);

    EXPECT_EQ(y.element_I32(0), 64516);
}

TEST(MatvecI8, MostNegativeValues) {
    // -128 * -128 = 16384 and -128 * 127 = -16256
    tnpu::Tensor w = make_i8({2,1}, {-128, -128});
    tnpu::Tensor x = make_i8({1}, {-128});
    tnpu::Tensor x2 = make_i8({1}, {127});

    EXPECT_EQ(tnpu::matvec_i8(w, x).element_I32(0), 16384);
    EXPECT_EQ(tnpu::matvec_i8(w, x2).element_I32(1), -16256);
}

TEST(MatvecI8, MixedSigns) {
    // -1*3 + 2*-4 + -5*-6 = -3 - 8 + 30 = 19
    tnpu::Tensor w = make_i8({1,3}, {-1, 2, -5});
    tnpu::Tensor x = make_i8({3}, {3, -4, -6});

    EXPECT_EQ(tnpu::matvec_i8(w, x).element_I32(0), 19);
}

TEST(MatvecI8, MatchesF32Version) {
    // same numbers through both versions should give the same answer
    tnpu::Tensor wI8 = make_i8({2,3}, {10, -20, 30, -40, 50, -60});
    tnpu::Tensor xI8 = make_i8({3}, {7, 8, -9});
    tnpu::Tensor wF32 = make_f32({2,3}, {10, -20, 30, -40, 50, -60});
    tnpu::Tensor xF32 = make_f32({3}, {7, 8, -9});

    tnpu::Tensor yI8 = tnpu::matvec_i8(wI8, xI8);
    tnpu::Tensor yF32 = tnpu::matvec_f32(wF32, xF32);

    EXPECT_FLOAT_EQ(static_cast<float>(yI8.element_I32(0)), yF32.element_F32(0));
    EXPECT_FLOAT_EQ(static_cast<float>(yI8.element_I32(1)), yF32.element_F32(1));
}

TEST(MatvecI8, WrongDTypeThrows) {
    tnpu::Tensor w = make_i8({2,2}, {1, 2, 3, 4});
    tnpu::Tensor x = make_i8({2}, {1, 2});
    tnpu::Tensor wF32 = make_f32({2,2}, {1, 2, 3, 4});
    tnpu::Tensor xI32({2}, tnpu::DType::I32);

    EXPECT_THROW(tnpu::matvec_i8(wF32, x), std::invalid_argument);
    EXPECT_THROW(tnpu::matvec_i8(w, xI32), std::invalid_argument);
}

TEST(MatvecI8, WrongRankThrows) {
    tnpu::Tensor w = make_i8({2,2}, {1, 2, 3, 4});
    tnpu::Tensor x = make_i8({2}, {1, 2});
    tnpu::Tensor flat = make_i8({4}, {1, 2, 3, 4});
    tnpu::Tensor x2D = make_i8({2,1}, {1, 2});

    EXPECT_THROW(tnpu::matvec_i8(flat, flat), std::invalid_argument);
    EXPECT_THROW(tnpu::matvec_i8(w, x2D), std::invalid_argument);
}

TEST(MatvecI8, SizeMismatchThrows) {
    tnpu::Tensor w = make_i8({2,3}, {1, 2, 3, 4, 5, 6});
    tnpu::Tensor x = make_i8({2}, {1, 2});

    EXPECT_THROW(tnpu::matvec_i8(w, x), std::invalid_argument);
}
