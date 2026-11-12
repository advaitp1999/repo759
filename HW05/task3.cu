#include "vscale.cuh"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <cuda_runtime.h>

int main(int argc, char *argv[]) {
    // ./task3 n
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " n\n";
        return 1;
    }
    unsigned int n = static_cast<unsigned int>(std::stoul(argv[1]));
    if (n == 0) {
        std::cerr << "n must be >= 1\n";
        return 1;
    }

    // Host arrays.
    float *hA = new float[n];
    float *hB = new float[n];

    // random_device seeds the engine once; mt19937 generates the stream;
    // the distributions shape each range.
    std::random_device rd;
    std::mt19937 generator(rd());
    // nextafter nudges the exclusive upper bound up one representable step,
    // so the intervals are CLOSED: a in [-10, 10], b in [0, 1].
    std::uniform_real_distribution<float> distA(-10.0f, std::nextafter(10.0f, 11.0f));
    std::uniform_real_distribution<float> distB(0.0f, std::nextafter(1.0f, 2.0f));
    for (unsigned int i = 0; i < n; ++i) {
        hA[i] = distA(generator);
        hB[i] = distB(generator);
    }

    // Device arrays + copy inputs over.
    float *dA, *dB;
    cudaMalloc((void **)&dA, n * sizeof(float));
    cudaMalloc((void **)&dB, n * sizeof(float));
    cudaMemcpy(dA, hA, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, n * sizeof(float), cudaMemcpyHostToDevice);

    // 1D config: 512 threads per block, enough blocks to cover n.
    const unsigned int threads_per_block = 512;
    unsigned int num_blocks = (n + threads_per_block - 1) / threads_per_block;

    // Time ONLY the kernel, with CUDA events.
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    vscale<<<num_blocks, threads_per_block>>>(dA, dB, n);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    // Copy the results back.
    cudaMemcpy(hB, dB, n * sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("%f\n", ms);        // time taken by the kernel, in ms
    std::printf("%f\n", hB[0]);     // first element of the resulting array
    std::printf("%f\n", hB[n - 1]); // last element of the resulting array

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    delete[] hA;
    delete[] hB;

    return 0;
}
