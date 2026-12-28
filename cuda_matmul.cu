#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cuda_runtime.h>

namespace py = pybind11;

// 1. EL KERNEL DE CUDA (Corre en paralelo en la GPU)
__global__ void matmulKernel(const float* A, const float* B, float* C, int N) {
    int fila = blockIdx.y * blockDim.y + threadIdx.y;
    int col  = blockIdx.x * blockDim.x + threadIdx.x;

    if (fila < N && col < N) {
        float suma = 0.0f;
        for (int k = 0; k < N; k++) {
            suma += A[fila * N + k] * B[k * N + col];
        }
        C[fila * N + col] = suma;
    }
}

py::array_t<float> multiplicar_cuda(py::array_t<float> inputA, py::array_t<float> inputB) {
    auto bufA = inputA.request();
    auto bufB = inputB.request();

    int N = bufA.shape[0]; // Asumimos matrices cuadradas N x N
    size_t bytes = N * N * sizeof(float);

    auto result = py::array_t<float>({N, N});
    auto bufC = result.request();

    float* h_A = static_cast<float*>(bufA.ptr);
    float* h_B = static_cast<float*>(bufB.ptr);
    float* h_C = static_cast<float*>(bufC.ptr);

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    dim3 hilos(16, 16);
    dim3 bloques((N + 15) / 16, (N + 15) / 16);

    matmulKernel<<<bloques, hilos>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return result;
}

PYBIND11_MODULE(cuda_matmul, m) {
    m.def("multiplicar_cuda", &multiplicar_cuda, "Multiplicacion de matrices en CUDA");
}

