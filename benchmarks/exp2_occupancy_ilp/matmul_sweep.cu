#include <stdio.h>
#include <cuda_runtime.h>

// Exp 2 — Occupancy sweep: matrix multiply with configurable block size
//
// The goal is NOT a fast matmul — it is to expose the occupancy-register tradeoff.
// You compile this file five times with different BLOCK_SIZE values:
//   nvcc -DBLOCK_SIZE=32  -o matmul_bs32  matmul_sweep.cu
//   nvcc -DBLOCK_SIZE=64  -o matmul_bs64  matmul_sweep.cu
//   nvcc -DBLOCK_SIZE=128 -o matmul_bs128 matmul_sweep.cu
//   nvcc -DBLOCK_SIZE=256 -o matmul_bs256 matmul_sweep.cu
//   nvcc -DBLOCK_SIZE=512 -o matmul_bs512 matmul_sweep.cu
// Each binary gives nvcc a different register budget to work with.
// Profile each with ncu to get occupancy + GFLOPS, then plot the curve.
//
// What the kernel should do:
//   Standard naive matrix multiply: C[row][col] = sum_k A[row][k] * B[k][col]
//   Launch with (BLOCK_SIZE, 1) threads per block.
//   Use 4096x4096 matrices — big enough that kernel time >> launch overhead.

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif

__global__ void matmul(/* TODO: A, B, C, M, N, K */)
{
    // TODO: compute row = blockIdx.y * BLOCK_SIZE + threadIdx.y (but threadIdx.y=0 here)
    // TODO: compute col = blockIdx.x * BLOCK_SIZE + threadIdx.x
    // TODO: bounds check
    // TODO: inner loop over k, accumulate into float acc
    // TODO: C[row*N + col] = acc
}

int main(void)
{
    // TODO: M=N=K=4096, cudaMalloc, warm-up, timed loop
    // TODO: GFLOPS = 2*M*N*K / time_seconds / 1e9
    return 0;
}
