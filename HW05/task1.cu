#include <cstdio>
#include <cuda_runtime.h>

// Each of the 8 threads computes a! for a = threadIdx.x + 1 (so a = 1..8)
// and prints "a!=b" followed by a newline.
__global__ void factorial_kernel() {
    int a = threadIdx.x + 1;        // 1 .. 8

    int b = 1;                      // b = a!
    for (int k = 2; k <= a; ++k) {
        b *= k;
    }

    std::printf("%d!=%d\n", a, b);
}

int main() {
    // 1 block, 8 threads
    factorial_kernel<<<1, 8>>>();

    // Wait for the kernel (and its printf output) to finish before main returns.
    cudaDeviceSynchronize();

    return 0;
}
