#include "matmul.cuh"

#include <cstdio>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <cuda_runtime.h>

int main(int argc, char* argv[]) {
    // ./task1 n threads_per_block
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " n threads_per_block\n";
        return 1;
    }
    size_t n = static_cast<size_t>(std::stoul(argv[1]));
    unsigned int threads_per_block = static_cast<unsigned int>(std::stoul(argv[2]));
    if (n == 0 || threads_per_block == 0) {
        std::cerr << "n and threads_per_block must be >= 1\n";
        return 1;
    }

    size_t total = n * n;
    size_t bytes = total * sizeof(float);

    // Host matrices, 1D row-major.
    float* hA = new float[total];
    float* hB = new float[total];
    float* hC = new float[total];

    // random_device seeds the engine once; mt19937 generates the stream;
    // nextafter makes the interval closed: [-1, 1].
    std::random_device rd;
    std::mt19937 generator(rd());
    std::uniform_real_distribution<float> dist(-1.0f, std::nextafter(1.0f, 2.0f));
    for (size_t i = 0; i < total; ++i) {
        hA[i] = dist(generator);
        hB[i] = dist(generator);
    }

    // Device memory.
    float *dA, *dB, *dC;
    cudaMalloc((void**)&dA, bytes);
    cudaMalloc((void**)&dB, bytes);
    cudaMalloc((void**)&dC, bytes);

    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);

    // Time ONLY the matmul call, with CUDA events.
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    matmul(dA, dB, dC, n, threads_per_block);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    // Bring the result back.
    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);

    std::printf("%f\n", hC[total - 1]);  // last element of the resulting matrix
    std::printf("%f\n", ms);             // matmul time in milliseconds

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    delete[] hA;
    delete[] hB;
    delete[] hC;

    return 0;
}
