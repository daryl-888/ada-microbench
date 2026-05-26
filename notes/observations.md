# Observations

Running notes on unexpected results, patterns, and things to investigate.
Not structured like the experiment log — this is the scratch space.
If an observation becomes a finding, move it to the paper outline.

---

## Ada Lovelace architecture notes

- AD104 die (RTX 4070 Super) vs AD102 die (RTX 4090): smaller die, 48 MB L2 vs 72 MB L2.
  Results may differ slightly from any AD102 benchmarks. Keep this in mind when comparing
  to Chips & Cheese (which used RTX 4090).
- Warp scheduler: Ada uses a "second-generation asynchronous" warp scheduler.
  Exactly how it differs from Turing's is not fully documented publicly.
  The architecture whitepaper has partial information.
- L1 cache on Ada is part of the 100 KB unified shared memory/L1 per SM.
  The split between shared memory and L1 is configurable per kernel.
  Default is 50/50 unless cudaFuncSetAttribute is used.

---

## Methodology decisions

- **200 MB minimum for GDDR6X tier**: Ada's 48 MB L2 means any working set under
  ~100 MB could be partially served by L2. Used 256 MB to be safe — ≥5× the L2 size.
- **Warm-up pass**: always run one kernel pass before timing. First pass primes
  the TLB and JIT compilation path.
- **10 iterations averaged**: single-run timing has ±5–10% variance on CUDA.
  10 iterations averaged brings this under ±1–2%.
- **ncu serializes kernel execution**: ncu profiling runs kernels one at a time,
  serializing concurrent execution. Timing numbers from ncu will differ from
  wall-clock timing. Use CUDA events (as in the kernel code) for bandwidth numbers;
  use ncu for hardware counter metrics.

---

## Things to investigate

- [ ] Does the L1/shared memory split affect coalescing results? Try explicitly setting
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ...) and
      compare.
- [ ] Does the "duplicate read broadcast" optimization kick in for stride-2 at high
      occupancy? The hardware can broadcast one cache line to multiple threads if they
      read the same sector. This could inflate stride-2 bandwidth at L1/L2 tiers.
- [ ] FP16 vs FP32: coalescing behavior should be similar (sector size is fixed) but
      throughput/peak ratio will differ. Worth a follow-up.
- [ ] Cross-generation comparison: if access to an RTX 2070 Super (Turing) or older GPU
      is available, run identical kernels and compare bandwidth % of peak. The 48 MB L2
      should show a pronounced difference in L2-tier coalescing sensitivity.
