#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

__global__ void random_read(const float* __restrict__ src,
                            const int*   __restrict__ idx,
                            float* __restrict__ dst,
                            int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = src[idx[i]];
}

static void check(cudaError_t err, const char* ctx)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", ctx, cudaGetErrorString(err));
        exit(1);
    }
}

static void shuffle(int* arr, long long n)
{
    for (long long i = n - 1; i > 0; i--) {
        long long j = (long long)rand() % (i + 1);
        int tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
    }
}

int main(int argc, char** argv)
{
    float size_mb = (argc > 1) ? atof(argv[1]) : 256.0f;
    long long n   = (long long)(size_mb * 1024.0f * 1024.0f / sizeof(float));

    printf("random | size: %.1f MB | elements: %lld\n", size_mb, n);

    int* h_idx = (int*)malloc(n * sizeof(int));
    for (long long i = 0; i < n; i++) h_idx[i] = (int)i;
    srand(42);
    shuffle(h_idx, n);

    int   *d_idx;
    float *d_src, *d_dst;
    check(cudaMalloc(&d_src, n * sizeof(float)), "malloc src");
    check(cudaMalloc(&d_dst, n * sizeof(float)), "malloc dst");
    check(cudaMalloc(&d_idx, n * sizeof(int)),   "malloc idx");
    check(cudaMemset(d_src, 0, n * sizeof(float)), "memset src");
    check(cudaMemcpy(d_idx, h_idx, n * sizeof(int), cudaMemcpyHostToDevice), "memcpy idx");
    free(h_idx);

    int threads = 256;
    int blocks  = (n + threads - 1) / threads;

    random_read<<<blocks, threads>>>(d_src, d_idx, d_dst, n);
    check(cudaDeviceSynchronize(), "warmup");

    int iters = 10;
    cudaEvent_t t_start, t_stop;
    check(cudaEventCreate(&t_start), "event create");
    check(cudaEventCreate(&t_stop),  "event create");

    check(cudaEventRecord(t_start), "event record");
    for (int i = 0; i < iters; i++)
        random_read<<<blocks, threads>>>(d_src, d_idx, d_dst, n);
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
    check(cudaFree(d_idx), "free idx");

    return 0;
}
