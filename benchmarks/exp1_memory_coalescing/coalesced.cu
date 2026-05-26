#include <stdio.h>
#include <cuda_runtime.h>

// Exp 1 — Kernel 1: fully coalesced global memory read
//
// What this kernel should do:
//   Thread i reads element i from src[] and writes it to dst[].
//   Adjacent threads hit adjacent addresses → hardware merges into 1 transaction per warp.
//
// What to measure:
//   Time the kernel with CUDA events over N iterations.
//   Compute: achieved_BW = bytes_transferred / time_seconds
//   Report as GB/s and as % of the RTX 4070 Super's 504 GB/s theoretical peak.
//
// Data size note:
//   You must run this at three different sizes to isolate each cache tier:
//     ~100 KB  → fits in L1 per SM
//     ~10 MB   → fits in Ada's 48 MB L2
//     ~256 MB  → exceeds L2, finally hitting GDDR6X
//   Accept size_mb as a command-line argument so the run script can sweep.

__global__ void coalesced_read(/* TODO: parameters */)
{
    // TODO: compute global thread index
    // TODO: bounds check
    // TODO: dst[i] = src[i]
}

int main(int argc, char** argv)
{
    // TODO: parse size_mb from argv[1], default 256.0
    // TODO: cudaMalloc src and dst
    // TODO: warm-up launch
    // TODO: timed loop with cudaEvents
    // TODO: compute and print achieved bandwidth
    // TODO: cudaFree
    return 0;
}
