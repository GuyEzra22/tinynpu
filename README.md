# TinyNPU

[![CI](https://github.com/GuyEzra22/tinynpu/actions/workflows/ci.yml/badge.svg)](https://github.com/GuyEzra22/tinynpu/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
![Tests](https://img.shields.io/badge/tests-GoogleTest-2fd3b8)
![Status](https://img.shields.io/badge/status-in%20the%20fab-e3b341)

A C++ toolchain for a small AI accelerator (NPU), built step by step.

<p align="center">
  <img src="docs/assets/progress.svg" alt="Progress: 4 of 10 blocks done, MNIST in progress" width="820">
</p>

The goal is to run a small neural network on handwritten digits (MNIST) the way an AI chip would: weights quantized to int8, matrices split into tiles that fit on-chip memory, and a simulator that counts every clock cycle.

It's a work in progress. Right now the base is done: a tensor type, matrix-vector multiply in float and int8, and dense layers with ReLU and argmax, all tested on Linux and Windows.

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Architecture: training, quantizer, tiling compiler, cycle simulator, golden model, all built on the tensor core" width="820">
</p>

## Status

- [x] Build, tests and CI
- [x] Tensor
- [x] Matrix × vector (float and int8)
- [x] Dense layer, ReLU, argmax
- [ ] MNIST end to end (float)
- [ ] int8 quantization
- [ ] Cycle simulator
- [ ] Tiling compiler
- [ ] Cycles vs array size
- [ ] Draw-a-digit web demo

Design notes are in [docs/design.md](docs/design.md).

## Build

```bash
cmake -S . -B build -G Ninja
cmake --build build
./build/unit_tests
```

Needs CMake 3.20+, Ninja and a C++20 compiler. GoogleTest is downloaded automatically.
