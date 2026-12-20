#include <gtest/gtest.h>
#include <stdexcept>
#include "golden/dense.hpp"
#include "test_helper.hpp"

// ---------- dense_f32 ----------

TEST(Dense, NoActivation) {
    // [1 2]   [1]   [10]   [ 5 + 10]   [15]
    // [3 4] * [2] + [-20] = [11 - 20] = [-9]
    tnpu::Tensor w = make_f32({2,2}, {1, 2, 3, 4});
    tnpu::Tensor x = make_f32({2}, {1, 2});
    tnpu::Tensor b = make_f32({2}, {10, -20});
    tnpu::Tensor y = tnpu::dense_f32(w, x, b, tnpu::Activation::None);

    EXPECT_FLOAT_EQ(y.element_F32(0), 15.0f);
    EXPECT_FLOAT_EQ(y.element_F32(1), -9.0f);
}

TEST(Dense, ReLUZeroesNegatives) {
    // same numbers as above, -9 becomes 0
    tnpu::Tensor w = make_f32({2,2}, {1, 2, 3, 4});
    tnpu::Tensor x = make_f32({2}, {1, 2});
    tnpu::Tensor b = make_f32({2}, {10, -20});
    tnpu::Tensor y = tnpu::dense_f32(w, x, b, tnpu::Activation::ReLU);

    EXPECT_FLOAT_EQ(y.element_F32(0), 15.0f);
    EXPECT_FLOAT_EQ(y.element_F32(1), 0.0f);
}

TEST(Dense, ResultHasOneValuePerRow) {
    tnpu::Tensor w = make_f32({3,2}, {1, 1, 1, 1, 1, 1});
    tnpu::Tensor x = make_f32({2}, {1, 1});
    tnpu::Tensor b = make_f32({3}, {0, 0, 0});
    tnpu::Tensor y = tnpu::dense_f32(w, x, b, tnpu::Activation::None);

    EXPECT_EQ(y.dtype(), tnpu::DType::F32);
    EXPECT_EQ(y.dim(0), 3u);
}

TEST(Dense, BiasWrongSizeThrows) {
    tnpu::Tensor w = make_f32({2,2}, {1, 2, 3, 4});
    tnpu::Tensor x = make_f32({2}, {1, 2});
    tnpu::Tensor b = make_f32({3}, {1, 2, 3});

    EXPECT_THROW(tnpu::dense_f32(w, x, b, tnpu::Activation::None), std::invalid_argument);
}

TEST(Dense, BiasWrongTypeOrRankThrows) {
    tnpu::Tensor w = make_f32({2,2}, {1, 2, 3, 4});
    tnpu::Tensor x = make_f32({2}, {1, 2});
    tnpu::Tensor bI8 = make_i8({2}, {1, 2});
    tnpu::Tensor b2D = make_f32({2,1}, {1, 2});

    EXPECT_THROW(tnpu::dense_f32(w, x, bI8, tnpu::Activation::None), std::invalid_argument);
    EXPECT_THROW(tnpu::dense_f32(w, x, b2D, tnpu::Activation::None), std::invalid_argument);
}

TEST(Dense, BadWeightsOrInputThrows) {
    tnpu::Tensor w = make_f32({2,3}, {1, 2, 3, 4, 5, 6});
    tnpu::Tensor x = make_f32({2}, {1, 2});
    tnpu::Tensor b = make_f32({2}, {0, 0});

    EXPECT_THROW(tnpu::dense_f32(w, x, b, tnpu::Activation::None), std::invalid_argument);
}

TEST(Dense, TwoLayers) {
    tnpu::Tensor x = make_f32({4}, {1, 2, 0, -1});

    tnpu::Tensor w1 = make_f32({3,4}, { 1, 0,  2, -1,
                                        0, 1, -1,  1,
                                       -2, 1,  0,  3});
    tnpu::Tensor b1 = make_f32({3}, {0, 1, -1});

    tnpu::Tensor w2 = make_f32({2,3}, {1, -1, 2,
                                       3,  0, 1});
    tnpu::Tensor b2 = make_f32({2}, {0.5f, -1});

    // layer 1: [2, 1, -3] + b1 = [2, 2, -4] -> ReLU -> [2, 2, 0]
    tnpu::Tensor h = tnpu::dense_f32(w1, x, b1, tnpu::Activation::ReLU);
    EXPECT_FLOAT_EQ(h.element_F32(0), 2.0f);
    EXPECT_FLOAT_EQ(h.element_F32(1), 2.0f);
    EXPECT_FLOAT_EQ(h.element_F32(2), 0.0f);

    // layer 2: [0, 6] + b2 = [0.5, 5]
    tnpu::Tensor y = tnpu::dense_f32(w2, h, b2, tnpu::Activation::None);
    EXPECT_FLOAT_EQ(y.element_F32(0), 0.5f);
    EXPECT_FLOAT_EQ(y.element_F32(1), 5.0f);

    EXPECT_EQ(tnpu::argmax(y), 1u);
}

// ---------- argmax ----------

TEST(Argmax, FindsBiggest) {
    tnpu::Tensor v = make_f32({4}, {0.1f, 0.7f, 0.2f, 0.5f});

    EXPECT_EQ(tnpu::argmax(v), 1u);
}

TEST(Argmax, BiggestAtFirstOrLast) {
    tnpu::Tensor first = make_f32({3}, {9, 1, 2});
    tnpu::Tensor last = make_f32({3}, {1, 2, 9});

    EXPECT_EQ(tnpu::argmax(first), 0u);
    EXPECT_EQ(tnpu::argmax(last), 2u);
}

TEST(Argmax, AllNegative) {
    tnpu::Tensor v = make_f32({3}, {-5, -1, -3});

    EXPECT_EQ(tnpu::argmax(v), 1u);
}

TEST(Argmax, TieReturnsFirst) {
    tnpu::Tensor v = make_f32({4}, {1, 7, 3, 7});

    EXPECT_EQ(tnpu::argmax(v), 1u);
}

TEST(Argmax, WorksOnI32) {
    tnpu::Tensor v({4}, tnpu::DType::I32);
    v.element_I32(0) = -100;
    v.element_I32(1) = 5;
    v.element_I32(2) = 70000;
    v.element_I32(3) = 12;

    EXPECT_EQ(tnpu::argmax(v), 2u);
}

TEST(Argmax, SingleValue) {
    tnpu::Tensor v = make_f32({1}, {-3});

    EXPECT_EQ(tnpu::argmax(v), 0u);
}

TEST(Argmax, WrongRankOrTypeThrows) {
    tnpu::Tensor v2D = make_f32({2,2}, {1, 2, 3, 4});
    tnpu::Tensor vI8 = make_i8({3}, {1, 2, 3});

    EXPECT_THROW(tnpu::argmax(v2D), std::invalid_argument);
    EXPECT_THROW(tnpu::argmax(vI8), std::invalid_argument);
}
