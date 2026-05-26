#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// Exp 1 — Kernel 4: random (shuffled) global memory read
//
// What this kernel should do:
//   Each thread reads src[idx[i]] where idx[] is a pre-shuffled index array.
//   No two threads in a warp are guaranteed to hit the same cache line — this
//   is worst-case for the coalescing hardware.
//
// Implementation steps:
//   1. On the CPU: allocate int h_idx[n], fill 0..n-1, shuffle with Fisher-Yates
//   2. cudaMemcpy h_idx → d_idx
//   3. Kernel: dst[i] = src[idx[i]]   (one indirect load per thread)
//
// Fisher-Yates shuffle:
//   for i from n-1 down to 1:
//       j = random integer in [0, i]
//       swap arr[i] and arr[j]

__global__ void random_read(/* TODO: parameters including const int* idx */)
{
    // TODO: dst[i] = src[idx[i]]
}

int main(int argc, char** argv)
{
    // TODO: build + copy shuffle index array, same timing structure
    return 0;
}
