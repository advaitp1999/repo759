#include "matmul.cuh"

#include <cuda_runtime.h>

// One thread computes ONE element of C.
// 1D configuration: the global thread index enumerates the n*n output elements.
__global__ void matmul_kernel(const float* A, const float* B, float* C, size_t n) {
    // Cast to size_t BEFORE multiplying: blockIdx.x * blockDim.x is unsigned int
    // arithmetic and would overflow for large grids.
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    size_t total = n * n;
    if (i < total) {
        size_t row = i / n;      // which row of C (and of A)
        size_t col = i % n;      // which column of C (and of B)

        float sum = 0.0f;
        for (size_t k = 0; k < n; ++k) {
            sum += A[row * n + k] * B[k * n + col];
        }
        C[row * n + col] = sum;
    }
}

// Host wrapper: one launch, threads_per_block threads per block,
// enough blocks to cover all n*n output elements.
void matmul(const float* A, const float* B, float* C, size_t n,
            unsigned int threads_per_block) {
    size_t total = n * n;
    size_t num_blocks = (total + threads_per_block - 1) / threads_per_block;

    matmul_kernel<<<num_blocks, threads_per_block>>>(A, B, C, n);

    cudaDeviceSynchronize();
}
