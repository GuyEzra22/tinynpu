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
