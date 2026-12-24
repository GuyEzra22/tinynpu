#include "golden/mnist.hpp"
#include "golden/dense.hpp"
#include "io/load.hpp"
#include <stdexcept>
#include<string>

tnpu::MnistModel tnpu::load_mnist_model(const std::string& dir){

    std::string w1Path = dir + "/" + "fc1_weight.bin";
    tnpu::Tensor w1_ = load_f32(w1Path, {64,784});

    std::string b1Path = dir + "/" + "fc1_bias.bin";
    tnpu::Tensor b1_ = load_f32(b1Path, {64});

    std::string w2Path = dir + "/" + "fc2_weight.bin";
    tnpu::Tensor w2_ = load_f32(w2Path, {10,64});

    std::string b2Path = dir + "/" + "fc2_bias.bin";
    tnpu::Tensor b2_ = load_f32(b2Path, {10});

    return MnistModel{w1_, b1_, w2_, b2_};
}

tnpu::Tensor tnpu::image_to_tensor(const std::vector<std::uint8_t>& pixels, std::size_t index){

    if(((index+1)*784) > pixels.size()){
        throw std::out_of_range("image_to_tensor: index " + std::to_string(index) +
            " is out of range, pixels hold " + std::to_string(pixels.size() / 784) + " images");
    }

    tnpu::Tensor t({784}, tnpu::DType::F32);
    
    std::size_t start = index*784;
    for(std::size_t p = 0; p < 784; p++){
        t.element_F32(p) = pixels[start+p]/255.0f;
    }

    return t;
}

std::size_t tnpu::predict(const tnpu::MnistModel& model, const tnpu::Tensor& image){
    
    tnpu::Tensor layer1 = dense_f32(model.w1, image, model.b1, tnpu::Activation::ReLU);
    tnpu::Tensor layer2 = dense_f32(model.w2, layer1, model.b2, tnpu::Activation::None);

    return tnpu::argmax(layer2);
}