#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "golden/mnist.hpp"
#include "io/load.hpp"

static const std::string dataDir = TNPU_DATA_DIR;
static const std::string weightsDir = dataDir + "/weights";

// ---------- load_mnist_model ----------

TEST(MnistModel, LoadsAllWeights) {
    tnpu::MnistModel model = tnpu::load_mnist_model(weightsDir);

    EXPECT_EQ(model.w1.shape(), (std::vector<std::size_t>{64, 784}));
    EXPECT_EQ(model.b1.shape(), (std::vector<std::size_t>{64}));
    EXPECT_EQ(model.w2.shape(), (std::vector<std::size_t>{10, 64}));
    EXPECT_EQ(model.b2.shape(), (std::vector<std::size_t>{10}));
}

TEST(MnistModel, MissingFolderThrows) {
    EXPECT_THROW(tnpu::load_mnist_model("no_such_folder"), std::runtime_error);
}

// ---------- image_to_tensor ----------

TEST(MnistImage, ScalesPixelsToZeroOne) {
    // two images, all 0. put some values in the second one
    std::vector<std::uint8_t> pixels(2 * 784, 0);
    pixels[784 + 0] = 255;
    pixels[784 + 1] = 51;
    pixels[784 + 783] = 255;

    tnpu::Tensor x = tnpu::image_to_tensor(pixels, 1);

    EXPECT_EQ(x.dtype(), tnpu::DType::F32);
    EXPECT_EQ(x.numElements(), 784u);
    EXPECT_FLOAT_EQ(x.element_F32(0), 1.0f);
    EXPECT_FLOAT_EQ(x.element_F32(1), 0.2f);
    EXPECT_FLOAT_EQ(x.element_F32(2), 0.0f);
    EXPECT_FLOAT_EQ(x.element_F32(783), 1.0f);
}

TEST(MnistImage, IndexPastEndThrows) {
    std::vector<std::uint8_t> pixels(3 * 784, 0);

    EXPECT_NO_THROW(tnpu::image_to_tensor(pixels, 2));
    EXPECT_THROW(tnpu::image_to_tensor(pixels, 3), std::out_of_range);
}

// ---------- predict ----------

TEST(MnistPredict, MatchesPython) {
    tnpu::MnistModel model = tnpu::load_mnist_model(weightsDir);
    std::vector<std::uint8_t> images = tnpu::load_u8(dataDir + "/sample/images.bin");
    std::vector<std::uint8_t> preds = tnpu::load_u8(dataDir + "/sample/preds.bin");

    for (std::size_t i = 0; i < 100; i++) {
        EXPECT_EQ(tnpu::predict(model, tnpu::image_to_tensor(images, i)), preds[i]) << "image " << i;
    }
}

TEST(MnistPredict, MostAnswersRight) {
    tnpu::MnistModel model = tnpu::load_mnist_model(weightsDir);
    std::vector<std::uint8_t> images = tnpu::load_u8(dataDir + "/sample/images.bin");
    std::vector<std::uint8_t> labels = tnpu::load_u8(dataDir + "/sample/labels.bin");

    std::size_t correct = 0;
    for (std::size_t i = 0; i < 100; i++) {
        if (tnpu::predict(model, tnpu::image_to_tensor(images, i)) == labels[i]) {
            correct++;
        }
    }
    EXPECT_GE(correct, 90u);
}
