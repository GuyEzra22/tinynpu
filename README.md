# TinyNPU

[![CI](https://github.com/GuyEzra22/tinynpu/actions/workflows/ci.yml/badge.svg)](https://github.com/GuyEzra22/tinynpu/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![Tests](https://img.shields.io/badge/tests-GoogleTest-2fd3b8)
![Status](https://img.shields.io/badge/status-in%20the%20fab-e3b341)

**A neural processing unit, built from the software side.** TinyNPU is a C++ toolchain for a small AI accelerator: a golden reference model, int8 quantization, a tiling compiler, and a cycle-level simulator of the chip itself, with the goal of recognizing handwritten MNIST digits end to end and reporting exactly how many clock cycles it took.

<p align="center">
  <img src="docs/assets/progress.svg" alt="Tape-out progress: 3 of 10 blocks done, dense layers in progress" width="820">
</p>

> [!NOTE]
> **This chip is still in the fab.** TinyNPU is being built in the open, one block at a time. Everything marked *done* is implemented and covered by tests that run on Linux and Windows on every push. Everything else is the plan. Follow along, or come back in a few weeks.

## Why

Every AI chip, from phone NPUs to datacenter accelerators, spends most of its life doing one thing: multiplying matrices by vectors, in low-precision integers, as fast as its memory allows. The interesting engineering isn't the math. It's everything around it: how numbers are squeezed from float32 into int8 without losing accuracy, how a big matrix is cut into tiles that fit a few kilobytes of on-chip SRAM, and how many cycles the whole thing really costs.

TinyNPU builds that whole path in plain C++, so every step can be read, tested, and measured.

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Architecture: Python training produces weights; the C++ quantizer, compiler and simulator produce a prediction and a cycle count; the golden model must match; everything sits on the Tensor core" width="820">
</p>

| Block | What it does | Status |
|---|---|---|
| **Tensor core** | Shape + dtype + one flat row-major buffer. Every access is checked: wrong type or position throws instead of reading garbage. | ✅ done |
| **Golden model** | The slow, obviously-correct math (`matvec`, dense layers, ReLU, argmax) that every faster path must match bit for bit. | 🔨 in progress |
| **Quantizer** | Converts trained float32 weights to int8 and measures the accuracy cost. Sums accumulate in int32, like real NPUs. | ⏳ queued |
| **Tiling compiler** | Splits large matrices into tiles that fit on-chip memory and schedules the work. | ⏳ queued |
| **Cycle simulator** | Models DMA transfers, SRAM, and an 8×8 multiply-accumulate array, counting every cycle. | ⏳ queued |

## What works today

```cpp
#include "common/tensor.hpp"
#include "golden/matvec.hpp"

// 3 stores x 2 items: each row is one store's prices
tnpu::Tensor W({3, 2}, tnpu::DType::F32);
const float prices[3][2] = {{5, 4}, {6, 3}, {4, 5}};
for (std::size_t r = 0; r < 3; r++)
    for (std::size_t c = 0; c < 2; c++)
        W.element_F32(W.position(r, c)) = prices[r][c];

// the shopping list: 2 apples, 3 breads
tnpu::Tensor x({2}, tnpu::DType::F32);
x.element_F32(0) = 2;
x.element_F32(1) = 3;

tnpu::Tensor y = tnpu::matvec_f32(W, x);   // one total per store: 22, 21, 23
```

That's the operation an AI chip runs all day: one dot product per row. `matvec_i8` does the same with int8 inputs, keeping every sum in int32 so nothing overflows, which is how real NPUs do it. Dense layers are next.

## Roadmap

- [x] Build system, GoogleTest, CI on Linux and Windows
- [x] Tensor core: shape, dtype, checked element access, row-major `position(row, col)`
- [x] `matvec_f32`, the golden float matrix × vector
- [x] `matvec_i8`: int8 inputs, int32 accumulation
- [ ] Dense layer, ReLU, argmax
- [ ] MNIST end to end with the float golden model
- [ ] int8 quantization, with accuracy before vs after
- [ ] Cycle-level simulator: DMA, SRAM, 8×8 MAC array
- [ ] Tiling compiler
- [ ] Design-space study: cycles vs array size
- [ ] Draw-a-digit web demo (WebAssembly)

## Design choices

- **One flat buffer, row-major.** Memory is a line of bytes on real hardware too, so the simulator can move tensors exactly the way DMA does.
- **int8 in, int32 out.** One int8 × int8 product can reach 16,384, so sums are accumulated in int32, the standard NPU approach.
- **Validate once, trust everywhere.** The constructor rejects bad shapes, so every Tensor that exists is valid. Access is checked and errors name the actual numbers involved.
- **Const-correct API.** Read-only functions take `const Tensor&`, and every element accessor has a read-only twin, so the compiler enforces who may write.
- **Golden model first.** The simple version is written and tested before any optimized one, and every faster path must match it exactly.

## Build and test

Requires CMake 3.20+, Ninja, and a C++17 compiler (GCC, Clang, or MSYS2 UCRT64 on Windows). GoogleTest is downloaded automatically.

```bash
cmake -S . -B build -G Ninja
cmake --build build
./build/unit_tests
```

Run one group: `./build/unit_tests --gtest_filter='Matvec*'`

## Layout

```
src/common/   Tensor: the data structure everything else uses
src/golden/   reference math: matvec, dense, argmax
tests/        GoogleTest suites, one per module
docs/         devlog and diagrams
```

## License

MIT. See [LICENSE](LICENSE).
