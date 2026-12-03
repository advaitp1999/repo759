#include "matmul.cuh"

#include <cuda_runtime.h>

// Tiled matrix multiplication, C = A*B, row-major n x n.
//
// 2D configuration: each block computes one block_dim x block_dim tile of C.
// Shared memory holds one tile of A and one tile of B per iteration.
// Works for arbitrary n: tiles that hang off the edge are zero-padded.
template <typename T>
__global__ void matmul_kernel(const T *A, const T *B, T *C, unsigned int n) {
    // Dynamic shared memory cannot be declared as `extern __shared__ T[]` in a
    // template (one symbol, several types), so take raw bytes and reinterpret.
    extern __shared__ __align__(16) unsigned char smem_raw[];
    T *sA = reinterpret_cast<T *>(smem_raw);
    T *sB = sA + static_cast<size_t>(blockDim.x) * blockDim.y;

    const unsigned int bd = blockDim.x;          // == blockDim.y == block_dim
    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;

    const unsigned int row = blockIdx.y * bd + ty;   // row of C (and of A)
    const unsigned int col = blockIdx.x * bd + tx;   // col of C (and of B)

    T sum = static_cast<T>(0);

    const unsigned int num_tiles = (n + bd - 1) / bd;
    for (unsigned int t = 0; t < num_tiles; ++t) {
        const unsigned int a_col = t * bd + tx;      // column of A for this tile
        const unsigned int b_row = t * bd + ty;      // row of B for this tile

        // Zero-pad anything outside the matrix so the inner product is unaffected.
        sA[ty * bd + tx] = (row < n && a_col < n)
                         ? A[static_cast<size_t>(row) * n + a_col] : static_cast<T>(0);
        sB[ty * bd + tx] = (b_row < n && col < n)
                         ? B[static_cast<size_t>(b_row) * n + col] : static_cast<T>(0);

        __syncthreads();                             // tiles are loaded

        for (unsigned int k = 0; k < bd; ++k) {
            sum += sA[ty * bd + k] * sB[k * bd + tx];
        }

        __syncthreads();                             // done before overwriting tiles
    }

    if (row < n && col < n) {
        C[static_cast<size_t>(row) * n + col] = sum;
    }
}

// One kernel launch, 2D blocks of block_dim x block_dim.
template <typename T>
__host__ void matmul(const T *A, const T *B, T *C, unsigned int n,
                     unsigned int block_dim) {
    dim3 threads(block_dim, block_dim);
    unsigned int grid = (n + block_dim - 1) / block_dim;
    dim3 blocks(grid, grid);

    // Two tiles of block_dim x block_dim elements of type T.
    size_t shmem_bytes = 2 * static_cast<size_t>(block_dim) * block_dim * sizeof(T);

    matmul_kernel<T><<<blocks, threads, shmem_bytes>>>(A, B, C, n);

    cudaDeviceSynchronize();
}

__host__ void matmul_1(const int *A, const int *B, int *C, unsigned int n,
                       unsigned int block_dim) {
    matmul<int>(A, B, C, n, block_dim);
}

__host__ void matmul_2(const float *A, const float *B, float *C, unsigned int n,
                       unsigned int block_dim) {
    matmul<float>(A, B, C, n, block_dim);
}

__host__ void matmul_3(const double *A, const double *B, double *C, unsigned int n,
                       unsigned int block_dim) {
    matmul<double>(A, B, C, n, block_dim);
}
