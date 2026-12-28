# CUDA C++ Matrix Multiplication Engine (Python Bindings)

A high-performance matrix multiplication engine built from scratch in **CUDA C++** and exposed as a native Python extension module via **pybind11**. 

This project demonstrates low-level GPU parallel programming, manual Host-to-Device memory management, and seamless C++/Python interoperability—achieving a **3,255.8x speedup** over pure Python execution.

---

## Architecture & Technical Highlights

* **Parallel 2D CUDA Kernel (`__global__`):** Maps a 2D grid of thread blocks (`16x16` threads per block) directly onto flattened 1D row-major matrices (`row * N + col`), eliminating nested CPU loops by computing every output element concurrently.
* **Explicit Memory Management:** Handles raw device pointers (`cudaMalloc`, `cudaFree`) and synchronous Host \(\leftrightarrow\) Device memory transfers (`cudaMemcpyHostToDevice`, `cudaMemcpyDeviceToHost`).
* **Zero-Overhead Python Integration (`pybind11`):** Bridges NumPy `float32` array buffers directly to C++ pointers, compiling into a shared object library (`cuda_matmul.so`) importable in Python just like PyTorch or NumPy.

---

## Development Environment & Hardware Note

* **Execution Environment:** Developed, compiled (`nvcc -O3 -arch=sm_75`), and benchmarked on **Google Colab** using an **NVIDIA Tesla T4 GPU** (Turing architecture, CUDA 13.0).
* **Hardware Context:** Because my local workstation runs on an AMD Radeon GPU without native CUDA hardware support, I leveraged cloud GPU instances to build, profile, and validate real NVIDIA CUDA C++ kernels without hardware bottlenecks.

---

## Benchmark & Telemetry (NVIDIA Tesla T4)

Standardized benchmark comparing a sequential pure Python implementation against the custom CUDA C++ kernel on square `300 × 300` (`float32`) matrices:

| Implementation | Execution Time | Speedup vs. Python | Numerical Validation (`np.allclose`) |
| :--- | :---: | :---: | :---: |
| **Pure Python (Sequential)** | `3215.16 ms` | `1.0x` (Baseline) | Reference |
| **Custom CUDA C++ Kernel** | `0.99 ms` | **`3,255.8x`** | `True` (Exact match within `1e-3`) |

---

## Repository Structure

```text
├── cuda_matmul.cu    # CUDA C++ kernel implementation and pybind11 module bindings
├── benchmark.py      # Python benchmarking suite and NumPy numerical verification
└── README.md         # Architecture overview, telemetry results, and build instructions
```

---

## How to Build & Run (Google Colab / Linux with NVIDIA GPU)

1. **Install `pybind11`:**
   ```bash
   pip install pybind11
   ```

2. **Compile the CUDA C++ source into a Python shared library:**
   ```bash
   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \$(python3 -m pybind11 --includes) cuda_matmul.cu -o cuda_matmul.so
   ```
   *(Note: Adjust `-arch=sm_75` according to your target NVIDIA GPU compute capability).*

3. **Run the benchmark and validation script:**
   ```bash
   python3 benchmark.py
   ```

---
,
## Roadmap (Next Optimizations)
* [ ] **Shared Memory Tiling (`__shared__`):** Implement block-level matrix tiling to minimize global VRAM bandwidth bottlenecks on larger matrices (`2048 × 2048+`).
* [ ] **CUDA Events Profiling:** Add hardware-level `cudaEvent_t` telemetry to isolate kernel execution latency from Host-Device memory transfer overhead.
