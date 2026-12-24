#include "io/load.hpp"
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

tnpu::Tensor tnpu::load_f32(const std::string& path, const std::vector<std::size_t>& shape){

    tnpu::Tensor t(shape, tnpu::DType::F32);

    std::ifstream file(path, std::ios::binary);
    if(!file){
        throw std::runtime_error("load_f32: cannot open " + path);
    }

    file.seekg(0, std::ios::end);
    std::size_t fileSize = file.tellg();
    file.seekg(0);

    if(fileSize != t.byteSize()){
        throw std::runtime_error("load_f32: " + path + " has " + std::to_string(fileSize) +
            " bytes, but the shape needs " + std::to_string(t.byteSize()));
    }

    std::vector<float> temp(t.numElements());
    file.read(reinterpret_cast<char*>(temp.data()), t.byteSize());
    if(!file){
        throw std::runtime_error("load_f32: could not read all of " + path);
    }

    for(std::size_t i = 0; i < t.numElements(); i++){
        t.element_F32(i) = temp[i];
    }
    
    return t;
}   

std::vector<std::uint8_t> tnpu::load_u8(const std::string& path){
    
    std::ifstream file(path, std::ios::binary);
    if(!file){
        throw std::runtime_error("load_u8: cannot open " + path);
    }

    file.seekg(0, std::ios::end);
    std::streampos fileSize = file.tellg();
    if(fileSize < 0){
        throw std::runtime_error("load_u8: cannot get the size of " + path);
    }
    std::size_t size = static_cast<std::size_t>(fileSize);
    file.seekg(0);

    std::vector<std::uint8_t> bytes(size);
    file.read(reinterpret_cast<char*>(bytes.data()), size);
    if(!file){
        throw std::runtime_error("load_u8: could not read all of " + path);
    }

    return bytes;
}