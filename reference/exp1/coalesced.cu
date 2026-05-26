#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// Fully coalesced global memory read.
// Thread i reads element i — 32 consecutive threads hit 32 consecutive 4-byte
// addresses, collapsing into a single 128-byte L1 sector transaction per warp.
__global__ void coalesced_read(const float* __restrict__ src,
                               float* __restrict__ dst,
                               int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = src[i];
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
    long long n = (long long)(size_mb * 1024.0f * 1024.0f / sizeof(float));

    printf("coalesced | size: %.1f MB | elements: %lld\n", size_mb, n);

    float *d_src, *d_dst;
    check(cudaMalloc(&d_src, n * sizeof(float)), "malloc src");
    check(cudaMalloc(&d_dst, n * sizeof(float)), "malloc dst");
    check(cudaMemset(d_src, 0, n * sizeof(float)), "memset");

    int threads = 256;
    int blocks  = (n + threads - 1) / threads;

    // Warm-up
    coalesced_read<<<blocks, threads>>>(d_src, d_dst, n);
    check(cudaDeviceSynchronize(), "warmup sync");

    int iters = 10;
    cudaEvent_t t_start, t_stop;
    check(cudaEventCreate(&t_start), "event create");
    check(cudaEventCreate(&t_stop),  "event create");

    check(cudaEventRecord(t_start), "event record");
    for (int i = 0; i < iters; i++)
        coalesced_read<<<blocks, threads>>>(d_src, d_dst, n);
    check(cudaEventRecord(t_stop), "event record");
    check(cudaEventSynchronize(t_stop), "event sync");

    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, t_start, t_stop), "elapsed");
    float ms_per_iter = ms / iters;

    double bytes = (double)n * sizeof(float);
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
