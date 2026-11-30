#include "reduce.cuh"

#include <cstdio>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <cuda_runtime.h>

int main(int argc, char *argv[]) {
    // ./task2 N threads_per_block
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " N threads_per_block\n";
        return 1;
    }
    unsigned int N                 = static_cast<unsigned int>(std::stoul(argv[1]));
    unsigned int threads_per_block = static_cast<unsigned int>(std::stoul(argv[2]));
    if (N == 0 || threads_per_block == 0) {
        std::cerr << "N and threads_per_block must be >= 1\n";
        return 1;
    }

    // Host array of N random floats in [-1, 1] (closed interval).
    float *hA = new float[N];
    std::random_device rd;
    std::mt19937 generator(rd());
    std::uniform_real_distribution<float> dist(-1.0f, std::nextafter(1.0f, 2.0f));
    for (unsigned int i = 0; i < N; ++i) {
        hA[i] = dist(generator);
    }

    // Device input array, filled from the host.
    float *dInput;
    cudaMalloc((void **)&dInput, static_cast<size_t>(N) * sizeof(float));
    cudaMemcpy(dInput, hA, static_cast<size_t>(N) * sizeof(float), cudaMemcpyHostToDevice);

    // Device output array: one slot per block of the FIRST kernel call.
    // Kernel 4 has each block consume 2 * threads_per_block elements.
    unsigned int num_blocks = (N + threads_per_block * 2 - 1) / (threads_per_block * 2);
    float *dOutput;
    cudaMalloc((void **)&dOutput, static_cast<size_t>(num_blocks) * sizeof(float));

    // Time ONLY the reduce call, with CUDA events.
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    reduce(&dInput, &dOutput, N, threads_per_block);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    // reduce() swaps the pointers each pass; the total ends up in dInput[0].
    float sum;
    cudaMemcpy(&sum, dInput, sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("%f\n", sum);   // the resulting sum
    std::printf("%f\n", ms);    // time taken by reduce, in milliseconds

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dInput);
    cudaFree(dOutput);
    delete[] hA;

    return 0;
}
