#include "vscale.cuh"

// Element-wise scale: b[i] = a[i] * b[i], for i in [0, n).
// Each thread handles at most ONE element.
__global__ void vscale(const float *a, float *b, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Guard: the last block may contain threads beyond the end of the arrays.
    if (i < n) {
        b[i] = a[i] * b[i];
    }
}
