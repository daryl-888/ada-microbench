#include <stdio.h>
#include <cuda_runtime.h>

// Exp 1 — Kernel 2: stride-2 global memory read
//
// What this kernel should do:
//   Thread i reads element (i * 2) from src[].
//   Adjacent threads are 8 bytes apart instead of 4 — a warp of 32 threads
//   spans two 128-byte cache lines rather than one. Sector utilization ~50%.
//
// Implementation hint:
//   The src buffer must be 2x the "active" size so stride-2 indices don't
//   go out of bounds. e.g. if you want 256 MB of active data, allocate 512 MB.
//
// Same timing + bandwidth reporting structure as coalesced.cu.

__global__ void stride2_read(/* TODO: parameters */)
{
    // TODO: compute addr = i * 2
    // TODO: bounds check against full buffer size
    // TODO: dst[i] = src[addr]
}

int main(int argc, char** argv)
{
    // TODO: same structure as coalesced.cu
    // Remember: allocate 2x, active = n/2, bytes = active * sizeof(float)
    return 0;
}
