#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#ifndef ILP_FACTOR
#define ILP_FACTOR 4
#endif

#define BLOCK_SIZE 128

__global__ void dotprod_ilp(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float* __restrict__ out,
                            int n)
{
    int base = (blockIdx.x * BLOCK_SIZE + threadIdx.x) * ILP_FACTOR;

    float acc[ILP_FACTOR];
    #pragma unroll
    for (int k = 0; k < ILP_FACTOR; k++)
        acc[k] = 0.0f;

    int stride = gridDim.x * BLOCK_SIZE * ILP_FACTOR;
    for (int i = base; i < n - (ILP_FACTOR - 1); i += stride) {
        #pragma unroll
        for (int k = 0; k < ILP_FACTOR; k++)
            acc[k] += A[i + k] * B[i + k];
    }

    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < ILP_FACTOR; k++)
        total += acc[k];

    if (threadIdx.x == 0)
        atomicAdd(out, total);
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
    long long n = 256LL * 1024 * 1024 / sizeof(float);

    printf("ILP variant | ILP_FACTOR=%d | n=%lld elements\n", ILP_FACTOR, n);

    float *d_A, *d_B, *d_out;
    check(cudaMalloc(&d_A,   n * sizeof(float)), "malloc A");
    check(cudaMalloc(&d_B,   n * sizeof(float)), "malloc B");
    check(cudaMalloc(&d_out, sizeof(float)),     "malloc out");
    check(cudaMemset(d_A,   0, n * sizeof(float)), "memset A");
    check(cudaMemset(d_B,   0, n * sizeof(float)), "memset B");
    check(cudaMemset(d_out, 0, sizeof(float)),     "memset out");

    int blocks = 56 * 4;

    dotprod_ilp<<<blocks, BLOCK_SIZE>>>(d_A, d_B, d_out, n);
    check(cudaDeviceSynchronize(), "warmup");
    check(cudaMemset(d_out, 0, sizeof(float)), "reset out");

    int iters = 10;
    cudaEvent_t t_start, t_stop;
    check(cudaEventCreate(&t_start), "event create");
    check(cudaEventCreate(&t_stop),  "event create");

    check(cudaEventRecord(t_start), "event record");
    for (int i = 0; i < iters; i++) {
        check(cudaMemset(d_out, 0, sizeof(float)), "reset out");
        dotprod_ilp<<<blocks, BLOCK_SIZE>>>(d_A, d_B, d_out, n);
    }
    check(cudaEventRecord(t_stop), "event record");
    check(cudaEventSynchronize(t_stop), "event sync");

    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, t_start, t_stop), "elapsed");
    float ms_per_iter = ms / iters;

    double gflops = 2.0 * n / (ms_per_iter * 1e-3) / 1e9;

    printf("  ilp_factor      : %d\n", ILP_FACTOR);
    printf("  avg kernel time : %.3f ms\n", ms_per_iter);
    printf("  achieved GFLOPS : %.1f\n", gflops);

    check(cudaEventDestroy(t_start), "event destroy");
    check(cudaEventDestroy(t_stop),  "event destroy");
    check(cudaFree(d_A), "free A");
    check(cudaFree(d_B), "free B");
    check(cudaFree(d_out), "free out");

    return 0;
}
