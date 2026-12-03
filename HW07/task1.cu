#include "matmul.cuh"

#include <cstdio>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <cuda_runtime.h>

int main(int argc, char *argv[]) {
    // ./task1 n block_dim
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " n block_dim\n";
        return 1;
    }
    unsigned int n         = static_cast<unsigned int>(std::stoul(argv[1]));
    unsigned int block_dim = static_cast<unsigned int>(std::stoul(argv[2]));
    if (n == 0 || block_dim == 0) {
        std::cerr << "n and block_dim must be >= 1\n";
        return 1;
    }
    if (block_dim * block_dim > 1024) {
        std::cerr << "block_dim*block_dim must be <= 1024 threads per block\n";
        return 1;
    }

    const size_t total = static_cast<size_t>(n) * n;

    std::random_device rd;
    std::mt19937 generator(rd());
    std::uniform_int_distribution<int>    dist_i(-10, 10);
    std::uniform_real_distribution<float> dist_f(-1.0f, std::nextafter(1.0f, 2.0f));
    std::uniform_real_distribution<double> dist_d(-1.0, std::nextafter(1.0, 2.0));

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float ms;

    // ---------------- matmul_1 : int ----------------
    {
        int *A, *B, *C;
        cudaMallocManaged(&A, total * sizeof(int));
        cudaMallocManaged(&B, total * sizeof(int));
        cudaMallocManaged(&C, total * sizeof(int));
        for (size_t i = 0; i < total; ++i) {
            A[i] = dist_i(generator);
            B[i] = dist_i(generator);
            C[i] = 0;
        }

        cudaEventRecord(start);
        matmul_1(A, B, C, n, block_dim);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&ms, start, stop);

        std::printf("%d\n", C[0]);
        std::printf("%d\n", C[total - 1]);
        std::printf("%f\n", ms);

        cudaFree(A); cudaFree(B); cudaFree(C);
    }

    // ---------------- matmul_2 : float ----------------
    {
        float *A, *B, *C;
        cudaMallocManaged(&A, total * sizeof(float));
        cudaMallocManaged(&B, total * sizeof(float));
        cudaMallocManaged(&C, total * sizeof(float));
        for (size_t i = 0; i < total; ++i) {
            A[i] = dist_f(generator);
            B[i] = dist_f(generator);
            C[i] = 0.0f;
        }

        cudaEventRecord(start);
        matmul_2(A, B, C, n, block_dim);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&ms, start, stop);

        std::printf("%f\n", C[0]);
        std::printf("%f\n", C[total - 1]);
        std::printf("%f\n", ms);

        cudaFree(A); cudaFree(B); cudaFree(C);
    }

    // ---------------- matmul_3 : double ----------------
    {
        double *A, *B, *C;
        cudaMallocManaged(&A, total * sizeof(double));
        cudaMallocManaged(&B, total * sizeof(double));
        cudaMallocManaged(&C, total * sizeof(double));
        for (size_t i = 0; i < total; ++i) {
            A[i] = dist_d(generator);
            B[i] = dist_d(generator);
            C[i] = 0.0;
        }

        cudaEventRecord(start);
        matmul_3(A, B, C, n, block_dim);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&ms, start, stop);

        std::printf("%f\n", C[0]);
        std::printf("%f\n", C[total - 1]);
        std::printf("%f\n", ms);

        cudaFree(A); cudaFree(B); cudaFree(C);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}
