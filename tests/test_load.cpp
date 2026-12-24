#include <gtest/gtest.h>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "io/load.hpp"

// writes raw bytes to a file in the temp folder and returns its path
static std::string write_file(const std::string& name, const void* data, std::size_t size) {
    std::string path = (std::filesystem::temp_directory_path() / name).string();
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(data), size);
    return path;
}

static const std::string dataDir = TNPU_DATA_DIR;

// ---------- load_f32 ----------

TEST(LoadF32, ReadsValuesRowByRow) {
    std::vector<float> values = {1.5f, -2.0f, 0.0f, 3.25f, 100.0f, -0.5f};
    std::string path = write_file("tnpu_f32.bin", values.data(), values.size() * sizeof(float));

    tnpu::Tensor t = tnpu::load_f32(path, {2, 3});

    EXPECT_EQ(t.dtype(), tnpu::DType::F32);
    EXPECT_EQ(t.dim(0), 2u);
    EXPECT_EQ(t.dim(1), 3u);
    for (std::size_t i = 0; i < values.size(); i++) {
        EXPECT_FLOAT_EQ(t.element_F32(i), values[i]);
    }
}

TEST(LoadF32, MissingFileThrows) {
    EXPECT_THROW(tnpu::load_f32("no_such_file.bin", {2}), std::runtime_error);
}

TEST(LoadF32, WrongSizeThrows) {
    std::vector<float> values = {1, 2, 3, 4, 5};
    std::string path = write_file("tnpu_f32_short.bin", values.data(), values.size() * sizeof(float));

    EXPECT_THROW(tnpu::load_f32(path, {2, 3}), std::runtime_error);  // file too small
    EXPECT_THROW(tnpu::load_f32(path, {2, 2}), std::runtime_error);  // file too big
}

TEST(LoadF32, LoadsExportedWeights) {
    tnpu::Tensor w1 = tnpu::load_f32(dataDir + "/weights/fc1_weight.bin", {64, 784});
    tnpu::Tensor b2 = tnpu::load_f32(dataDir + "/weights/fc2_bias.bin", {10});

    EXPECT_EQ(w1.numElements(), 64u * 784u);
    EXPECT_EQ(b2.numElements(), 10u);
}

// ---------- load_u8 ----------

TEST(LoadU8, ReadsAllBytes) {
    std::vector<std::uint8_t> bytes = {0, 7, 128, 255};
    std::string path = write_file("tnpu_u8.bin", bytes.data(), bytes.size());

    EXPECT_EQ(tnpu::load_u8(path), bytes);  // 128 and 255 stay positive
}

TEST(LoadU8, EmptyFileGivesNoBytes) {
    std::string path = write_file("tnpu_u8_empty.bin", nullptr, 0);

    EXPECT_TRUE(tnpu::load_u8(path).empty());
}

TEST(LoadU8, MissingFileThrows) {
    EXPECT_THROW(tnpu::load_u8("no_such_file.bin"), std::runtime_error);
}

TEST(LoadU8, LoadsExportedSample) {
    std::vector<std::uint8_t> images = tnpu::load_u8(dataDir + "/sample/images.bin");
    std::vector<std::uint8_t> labels = tnpu::load_u8(dataDir + "/sample/labels.bin");

    EXPECT_EQ(images.size(), 100u * 784u);
    ASSERT_EQ(labels.size(), 100u);
    for (std::uint8_t label : labels) {
        EXPECT_LT(label, 10);
    }
}
