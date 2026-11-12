#include <cstdio>
#include <iostream>
#include <random>
#include <cuda_runtime.h>

// Each thread writes a*x + y into its own distinct slot of dA.
//   x = threadIdx.x, y = blockIdx.x
// Slot index = blockIdx.x * blockDim.x + threadIdx.x  -> 0 .. 15
__global__ void compute_kernel(int *dA, int a) {
    int x = threadIdx.x;
    int y = blockIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    dA[idx] = a * x + y;
}

int main() {
    const int N = 16;

    // Generate 'a' randomly: random_device seeds the engine once,
    // mt19937 produces the stream, the distribution shapes the range.
    std::random_device rd;
    std::mt19937 generator(rd());
    std::uniform_int_distribution<int> dist(1, 10);
    int a = dist(generator);

    // Device array of 16 ints.
    int *dA;
    cudaMalloc((void **)&dA, N * sizeof(int));

    // 2 blocks, 8 threads per block.
    compute_kernel<<<2, 8>>>(dA, a);

    // Host array, then copy the results back device -> host.
    int *hA = new int[N];
    cudaMemcpy(hA, dA, N * sizeof(int), cudaMemcpyDeviceToHost);

    // Print the 16 values separated by a single space.
    for (int i = 0; i < N; ++i) {
        if (i > 0) std::printf(" ");
        std::printf("%d", hA[i]);
    }
    std::printf("\n");

    cudaFree(dA);
    delete[] hA;

    return 0;
}
