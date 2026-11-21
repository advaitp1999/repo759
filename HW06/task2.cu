#include "stencil.cuh"

#include <cstdio>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <cuda_runtime.h>

int main(int argc, char* argv[]) {
    // ./task2 n R threads_per_block
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " n R threads_per_block\n";
        return 1;
    }
    unsigned int n                 = static_cast<unsigned int>(std::stoul(argv[1]));
    unsigned int R                 = static_cast<unsigned int>(std::stoul(argv[2]));
    unsigned int threads_per_block = static_cast<unsigned int>(std::stoul(argv[3]));

    if (n == 0 || threads_per_block == 0) {
        std::cerr << "n and threads_per_block must be >= 1\n";
        return 1;
    }
    if (threads_per_block < 2 * R + 1) {
        std::cerr << "threads_per_block must be >= 2*R+1\n";
        return 1;
    }

    size_t mask_len    = 2 * static_cast<size_t>(R) + 1;
    size_t image_bytes = static_cast<size_t>(n) * sizeof(float);
    size_t mask_bytes  = mask_len * sizeof(float);

    // Host arrays.
    float* hImage  = new float[n];
    float* hOutput = new float[n];
    float* hMask   = new float[mask_len];

    // random_device seeds the engine once; mt19937 generates the stream;
    // nextafter makes the interval closed: [-1, 1].
    std::random_device rd;
    std::mt19937 generator(rd());
    std::uniform_real_distribution<float> dist(-1.0f, std::nextafter(1.0f, 2.0f));
    for (unsigned int i = 0; i < n; ++i) {
        hImage[i] = dist(generator);
    }
    for (size_t i = 0; i < mask_len; ++i) {
        hMask[i] = dist(generator);
    }

    // Device memory.
    float *dImage, *dOutput, *dMask;
    cudaMalloc((void**)&dImage,  image_bytes);
    cudaMalloc((void**)&dOutput, image_bytes);
    cudaMalloc((void**)&dMask,   mask_bytes);

    cudaMemcpy(dImage, hImage, image_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dMask,  hMask,  mask_bytes,  cudaMemcpyHostToDevice);

    // Time ONLY the stencil call, with CUDA events.
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    stencil(dImage, dMask, dOutput, n, R, threads_per_block);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    // Bring the result back.
    cudaMemcpy(hOutput, dOutput, image_bytes, cudaMemcpyDeviceToHost);

    std::printf("%f\n", hOutput[n - 1]);  // last element of the output array
    std::printf("%f\n", ms);              // stencil time in milliseconds

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dImage);
    cudaFree(dOutput);
    cudaFree(dMask);
    delete[] hImage;
    delete[] hOutput;
    delete[] hMask;

    return 0;
}
