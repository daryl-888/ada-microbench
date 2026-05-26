#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif

__global__ void matmul(const float* __restrict__ A,
                       const float* __restrict__ B,
                       float* __restrict__ C,
                       int M, int N, int K)
{
    int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;

    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += A[row * K + k] * B[k * N + col];

    C[row * N + col] = acc;
}

static void check(cudaError_t err, const char* ctx)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", ctx, cudaGetErrorString(err));
        exit(1);
    }
}

int main(void)
{
    int M = 4096, N = 4096, K = 4096;

    printf("matmul sweep | BLOCK_SIZE=%d | M=%d N=%d K=%d\n", BLOCK_SIZE, M, N, K);

    size_t bytes_A = (size_t)M * K * sizeof(float);
    size_t bytes_B = (size_t)K * N * sizeof(float);
    size_t bytes_C = (size_t)M * N * sizeof(float);

    float *d_A, *d_B, *d_C;
    check(cudaMalloc(&d_A, bytes_A), "malloc A");
    check(cudaMalloc(&d_B, bytes_B), "malloc B");
    check(cudaMalloc(&d_C, bytes_C), "malloc C");
    check(cudaMemset(d_A, 0, bytes_A), "memset A");
    check(cudaMemset(d_B, 0, bytes_B), "memset B");

    dim3 threads(BLOCK_SIZE, 1, 1);
    dim3 blocks((N + BLOCK_SIZE - 1) / BLOCK_SIZE,
                (M + BLOCK_SIZE - 1) / BLOCK_SIZE, 1);

    matmul<<<blocks, threads>>>(d_A, d_B, d_C, M, N, K);
    check(cudaDeviceSynchronize(), "warmup");

    int iters = 5;
    cudaEvent_t t_start, t_stop;
    check(cudaEventCreate(&t_start), "event create");
    check(cudaEventCreate(&t_stop),  "event create");

    check(cudaEventRecord(t_start), "event record");
    for (int i = 0; i < iters; i++)
        matmul<<<blocks, threads>>>(d_A, d_B, d_C, M, N, K);
    check(cudaEventRecord(t_stop), "event record");
    check(cudaEventSynchronize(t_stop), "event sync");

    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, t_start, t_stop), "elapsed");
    float ms_per_iter = ms / iters;

    double flops  = 2.0 * M * N * K;
    double gflops = flops / (ms_per_iter * 1e-3) / 1e9;

    printf("  block_size      : %d threads\n", BLOCK_SIZE);
    printf("  avg kernel time : %.3f ms\n", ms_per_iter);
    printf("  achieved GFLOPS : %.1f\n", gflops);

    check(cudaEventDestroy(t_start), "event destroy");
    check(cudaEventDestroy(t_stop),  "event destroy");
    check(cudaFree(d_A), "free A");
    check(cudaFree(d_B), "free B");
    check(cudaFree(d_C), "free C");

    return 0;
}
