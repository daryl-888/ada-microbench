#include <stdio.h>
#include <cuda_runtime.h>

// Exp 1 — Kernel 3: stride-16 global memory read
//
// What this kernel should do:
//   Thread i reads element (i * 16) from src[].
//   Adjacent threads are 64 bytes apart — a warp of 32 spans ~2048 bytes,
//   touching ~16 separate 128-byte sectors. Sector utilization ~6%.
//   This is near-worst-case for the coalescing hardware without going fully random.
//
// Implementation hint:
//   Allocate 16x the "active" size. Same timing structure as the others.

__global__ void stride16_read(/* TODO: parameters */)
{
    // TODO: addr = i * 16
    // TODO: bounds check
    // TODO: dst[i] = src[addr]
}

int main(int argc, char** argv)
{
    // TODO
    return 0;
}
