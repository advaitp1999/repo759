#include "reduce.cuh"

#include <cuda_runtime.h>

// Reduction "Kernel 4": first add during global load.
// Each block consumes 2 * blockDim.x elements: every thread loads two values
// and adds them while writing its single slot of shared memory. The remaining
// in-block reduction uses sequential addressing (no bank conflicts, no divergent
// modulo test). Shared memory is dynamically allocated: blockDim.x floats.
__global__ void reduce_kernel(float *g_idata, float *g_odata, unsigned int n) {
    extern __shared__ float sdata[];

    const unsigned int tid = threadIdx.x;

    // This thread's two source elements, 'blockDim.x' apart so that each
    // half-load is fully coalesced across the warp.
    const unsigned int i = blockIdx.x * (blockDim.x * 2) + tid;

    // Out-of-range contributions are 0 so arbitrary n works.
    float a = (i < n)               ? g_idata[i]               : 0.0f;
    float b = (i + blockDim.x < n)  ? g_idata[i + blockDim.x]  : 0.0f;
    sdata[tid] = a + b;                       // <-- the "first add during load"

    __syncthreads();

    // Sequential addressing. 'len' is the number of live partial sums; it is
    // halved (rounding up) each step, so this is correct for any blockDim.x and
    // reduces to the textbook s = blockDim.x/2 loop when blockDim.x is a power of 2.
    for (unsigned int len = blockDim.x; len > 1; ) {
        unsigned int half = (len + 1) / 2;
        if (tid < len - half) {
            sdata[tid] += sdata[tid + half];
        }
        __syncthreads();
        len = half;
    }

    // One partial sum per block.
    if (tid == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
}

// Repeatedly reduce until a single value remains. Nothing is summed on the host.
// After the final pass the total lives in (*input)[0].
__host__ void reduce(float **input, float **output, unsigned int N,
                     unsigned int threads_per_block) {
    unsigned int n = N;

    while (n > 1) {
        // Each block handles 2 * threads_per_block elements.
        unsigned int num_blocks =
            (n + threads_per_block * 2 - 1) / (threads_per_block * 2);

        size_t shmem_bytes = threads_per_block * sizeof(float);

        reduce_kernel<<<num_blocks, threads_per_block, shmem_bytes>>>(*input, *output, n);

        // The partial sums just written become the next pass's input.
        float *tmp = *input;
        *input  = *output;
        *output = tmp;

        n = num_blocks;
    }

    cudaDeviceSynchronize();
}
