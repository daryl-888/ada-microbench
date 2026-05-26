#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

__global__ void stride16_read(const float* __restrict__ src,
                              float* __restrict__ dst,
                              int n)
{
    int i    = blockIdx.x * blockDim.x + threadIdx.x;
    int addr = i * 16;
    if (addr < n)
        dst[i] = src[addr];
}

static void check(cudaError_t err, const char* ctx)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", ctx, cudaGetErrorString(err));
        exit(1);
    }
}

int main(int argc, char** argv)
{
    float size_mb = (argc > 1) ? atof(argv[1]) : 256.0f;
    long long n      = (long long)(size_mb * 1024.0f * 1024.0f / sizeof(float)) * 16;
    long long active = n / 16;

    printf("stride-16 | size: %.1f MB | active elements: %lld\n", size_mb, active);

    float *d_src, *d_dst;
    check(cudaMalloc(&d_src, n * sizeof(float)), "malloc src");
    check(cudaMalloc(&d_dst, active * sizeof(float)), "malloc dst");
    check(cudaMemset(d_src, 0, n * sizeof(float)), "memset");

    int threads = 256;
    int blocks  = (active + threads - 1) / threads;

    stride16_read<<<blocks, threads>>>(d_src, d_dst, n);
    check(cudaDeviceSynchronize(), "warmup");

    int iters = 10;
    cudaEvent_t t_start, t_stop;
    check(cudaEventCreate(&t_start), "event create");
    check(cudaEventCreate(&t_stop),  "event create");

    check(cudaEventRecord(t_start), "event record");
    for (int i = 0; i < iters; i++)
        stride16_read<<<blocks, threads>>>(d_src, d_dst, n);
    check(cudaEventRecord(t_stop), "event record");
    check(cudaEventSynchronize(t_stop), "event sync");

    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, t_start, t_stop), "elapsed");
    float ms_per_iter = ms / iters;

    double bytes = (double)active * sizeof(float);
    double gb_s  = bytes / (ms_per_iter * 1e-3) / 1e9;
    double pct   = gb_s / 504.0 * 100.0;

    printf("  avg kernel time : %.3f ms\n", ms_per_iter);
    printf("  achieved BW     : %.1f GB/s  (%.1f%% of 504 GB/s peak)\n", gb_s, pct);

    check(cudaEventDestroy(t_start), "event destroy");
    check(cudaEventDestroy(t_stop),  "event destroy");
    check(cudaFree(d_src), "free src");
    check(cudaFree(d_dst), "free dst");

    return 0;
}
