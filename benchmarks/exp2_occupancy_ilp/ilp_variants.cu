#include <stdio.h>
#include <cuda_runtime.h>

// Exp 2 — ILP variants at fixed occupancy
//
// Hold thread count constant (128 threads/block) and vary how much independent
// work each thread does per loop iteration. More independent instructions in
// flight = more ILP = warp scheduler has more to hide latency with.
//
// Compile four times:
//   nvcc -DILP_FACTOR=1 -o ilp_f1 ilp_variants.cu   (baseline: 1 multiply per iter)
//   nvcc -DILP_FACTOR=2 -o ilp_f2 ilp_variants.cu
//   nvcc -DILP_FACTOR=4 -o ilp_f4 ilp_variants.cu
//   nvcc -DILP_FACTOR=8 -o ilp_f8 ilp_variants.cu
//
// What the kernel should do:
//   Each thread computes ILP_FACTOR independent partial dot products in parallel,
//   then sums them at the end. Use #pragma unroll on the inner loop so the compiler
//   actually keeps them independent (not serialized).
//
//   Think of it as: instead of one accumulator, you have ILP_FACTOR accumulators,
//   each processing a different chunk of the array. Then sum those at the end.

#ifndef ILP_FACTOR
#define ILP_FACTOR 4
#endif

#define BLOCK_SIZE 128

__global__ void dotprod_ilp(/* TODO: A, B, out, n */)
{
    // TODO: base = (blockIdx.x * BLOCK_SIZE + threadIdx.x) * ILP_FACTOR
    // TODO: float acc[ILP_FACTOR] = {0}
    // TODO: loop over array in strides of gridDim.x * BLOCK_SIZE * ILP_FACTOR
    //         inner unrolled loop: acc[k] += A[i+k] * B[i+k]
    // TODO: sum acc[] into total
    // TODO: if (threadIdx.x == 0) atomicAdd(out, total)
}

int main(void)
{
    // TODO: n = 256MB / sizeof(float), time the kernel, report GFLOPS
    return 0;
}
