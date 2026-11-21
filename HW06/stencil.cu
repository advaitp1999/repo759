#include "stencil.cuh"

#include <cuda_runtime.h>

// 1D stencil with dynamically-allocated shared memory.
//
// Shared layout (one extern array, partitioned):
//   s_mask   : 2R+1            floats  - the entire mask
//   s_image  : blockDim.x + 2R floats  - this block's image tile plus R halo each side
//   s_output : blockDim.x      floats  - this block's output, before global write
//
// Ghost rule: image[i] = 1 for i < 0 or i > n-1.
__global__ void stencil_kernel(const float* image, const float* mask, float* output,
                               unsigned int n, unsigned int R) {
    extern __shared__ float smem[];

    const unsigned int tid     = threadIdx.x;
    const unsigned int bdim    = blockDim.x;
    const unsigned int maskLen = 2 * R + 1;
    const unsigned int tileLen = bdim + 2 * R;

    float* s_mask   = smem;
    float* s_image  = s_mask + maskLen;
    float* s_output = s_image + tileLen;

    // Signed arithmetic: blockStart + t - R can go negative at the left edge.
    const long long blockStart = static_cast<long long>(blockIdx.x) * bdim;
    const long long i          = blockStart + tid;

    // 1) Load the entire mask. blockDim.x >= 2R+1 is guaranteed, so one pass covers it.
    if (tid < maskLen) {
        s_mask[tid] = mask[tid];
    }

    // 2) Load the image tile with its halo: global indices blockStart-R .. blockStart+bdim-1+R.
    for (unsigned int t = tid; t < tileLen; t += bdim) {
        long long g = blockStart + static_cast<long long>(t) - static_cast<long long>(R);
        s_image[t] = (g < 0 || g >= static_cast<long long>(n)) ? 1.0f : image[g];
    }

    __syncthreads();   // shared memory is now fully populated

    // 3) Each thread computes ONE output element into shared memory.
    if (i < static_cast<long long>(n)) {
        float sum = 0.0f;
        for (unsigned int j = 0; j < maskLen; ++j) {
            // s_image[tid + j] holds image[i + (j - R)]
            sum += s_image[tid + j] * s_mask[j];
        }
        s_output[tid] = sum;
    }

    __syncthreads();   // outside the guard: every thread must reach it

    // 4) Write this block's output back to global memory.
    if (i < static_cast<long long>(n)) {
        output[i] = s_output[tid];
    }
}

__host__ void stencil(const float* image, const float* mask, float* output,
                      unsigned int n, unsigned int R, unsigned int threads_per_block) {
    unsigned int num_blocks = (n + threads_per_block - 1) / threads_per_block;

    // Dynamic shared memory: mask + image tile (with halo) + output tile.
    size_t shmem_bytes = (static_cast<size_t>(2 * R + 1)
                        + static_cast<size_t>(threads_per_block + 2 * R)
                        + static_cast<size_t>(threads_per_block)) * sizeof(float);

    stencil_kernel<<<num_blocks, threads_per_block, shmem_bytes>>>(image, mask, output, n, R);

    cudaDeviceSynchronize();
}
