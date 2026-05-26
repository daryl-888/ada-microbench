# Paper Outline

Target venue: ACM SRC at MICRO 2026 (2-page abstract) or MLArchSys workshop at ISCA.
GRFP Research Proposal component: October 2026.

---

## Working title

"Dissecting the NVIDIA Ada Lovelace Architecture via Microbenchmarking:
Memory Coalescing and Occupancy–ILP Tradeoffs on the RTX 4070 Super"

---

## Abstract (draft — fill after results)

GPU microbenchmarking has characterized Fermi (Wong 2010, Volkov 2010) and Turing
(Jia et al. 2018), establishing methodology for measuring memory bandwidth, cache
hierarchy, and occupancy-performance tradeoffs. Ada Lovelace (2022) introduced a
12× increase in L2 cache size (6 MB → 48 MB) and a revised warp scheduler that
invalidate direct comparisons with prior results. We extend the microbenchmarking
lineage to Ada Lovelace consumer hardware using the RTX 4070 Super (AD104, 56 SMs,
504 GB/s GDDR6X). We characterize [RESULT SUMMARY]. Our results show [KEY FINDING]
and establish updated methodology for researchers benchmarking on Ada Lovelace hardware.

---

## 1. Introduction

- GPU architecture evolves rapidly; published characterizations become outdated
- Prior work: Wong/Fermi, Volkov/Fermi, Jia/Turing — the lineage
- The Ada Lovelace 48 MB L2 as a methodological problem: old benchmark data sizes
  no longer isolate GDDR6X bandwidth
- Our contribution:
  1. Correct the methodology for Ada Lovelace's larger L2
  2. Quantify coalescing sensitivity across L1/L2/GDDR6X tiers on Ada
  3. Reproduce Volkov's occupancy–ILP tradeoff experiment on Ada Lovelace

---

## 2. Background and Related Work

### 2.1 The characterization lineage
- Wong et al. 2010: microbenchmarking method, Fermi
- Volkov 2010: occupancy–ILP tradeoff, Fermi
- Jia et al. 2018: Turing, updated numbers + warp scheduler characterization
- Chips and Cheese 2022: informal Ada (RTX 4090) — latency and cache bandwidth only,
  no coalescing study, no occupancy sweep, OpenCL not CUDA

### 2.2 Ada Lovelace architecture
- AD104: 56 SMs, 100 KB shared/L1 per SM, 48 MB L2
- 504 GB/s GDDR6X — theoretical peak
- Key deltas from Turing: L2 size, warp scheduler revision

### 2.3 Memory coalescing
- Warp-level address coalescing — sector model
- Hardware merger: 32 threads × 4 bytes → 1 × 128-byte transaction (coalesced)
- Stride-k: k × 4 bytes between adjacent threads → up to k transactions per warp

### 2.4 Occupancy and ILP
- Roofline model: compute-bound vs memory-bound
- Register pressure and occupancy tradeoff (Volkov 2010)
- Ada Lovelace's register file vs Fermi/Turing

---

## 3. Methodology

### 3.1 Experimental setup
- Hardware: RTX 4070 Super (AD104), CUDA 12.x, ncu version X
- Profiling: NVIDIA Nsight Compute, hardware performance counters
- Timing: CUDA events (10 iterations averaged, 1 warm-up pass)

### 3.2 Data size calibration for Ada Lovelace
- The 48 MB L2 problem — diagram showing L1/L2/GDDR6X working set regions
- Tiers: L1 (~100 KB), L2 (~10 MB), GDDR6X (256 MB — ≥5× L2 size)
- Why 256 MB: probability of L2 hit at 256 MB working set given 48 MB L2

### 3.3 Coalescing benchmark design
- Four access patterns: coalesced, stride-2, stride-16, random
- Metric: achieved bandwidth = bytes_transferred / kernel_time, normalized to 504 GB/s
- ncu metric: l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum

### 3.4 Occupancy–ILP benchmark design
- Matrix multiply at 5 thread block sizes: 32, 64, 128, 256, 512 threads/block
- Metric: achieved GFLOPS, occupancy % (sm__warps_active.avg.pct_of_peak_sustained_active)
- ILP variants: fixed 128 threads/block, ILP factors 1/2/4/8

---

## 4. Results

### 4.1 Experiment 1 — Memory Coalescing

[TABLE: access pattern × tier → % of peak bandwidth]
[FIGURE: bar chart — exp1_coalescing.pdf]

Key observations:
- GDDR6X tier: [coalesced X%, stride-2 X%, stride-16 X%, random X%]
- L2 tier: [numbers and comparison to GDDR6X tier]
- L1 tier: [numbers]
- Comparison to Jia 2018 / Turing at equivalent tiers: [delta and explanation]

### 4.2 Experiment 2 — Occupancy vs ILP

[FIGURE: occupancy % vs GFLOPS — exp2_occupancy_ilp.pdf]
[TABLE: Volkov/Fermi | Jia/Turing | This/Ada — crossover comparison]

Key observations:
- Ada Lovelace crossover point: [X] threads/block
- vs Volkov 2010 (Fermi): [shifted left/right, by how much]
- vs Jia 2018 (Turing): [shifted left/right, by how much]
- ILP variants at fixed occupancy: [what ILP_FACTOR gave peak GFLOPS]

---

## 5. Discussion

- The 48 MB L2 as a bandwidth buffer: how it changes the coalescing story
- Why the occupancy crossover shifted (if it did): architectural explanation
- Implications for Ada Lovelace kernel design: coalescing still matters at GDDR6X
  tier; at L2 tier, access pattern optimization less critical than on older GPUs
- Implications for LineAO-style access patterns (multi-scale sampling in 3D volumes):
  stride-like access at the GDDR6X tier costs [X]% bandwidth on Ada

---

## 6. Conclusion

- Established updated microbenchmarking methodology for Ada Lovelace (48 MB L2 ≥ 200 MB data)
- Quantified coalescing sensitivity across memory hierarchy tiers
- Located Ada Lovelace occupancy–ILP crossover, extending the Volkov/Jia lineage
- Data and code available at: github.com/daryl-888/ada-microbench

---

## Notes for GRFP proposal

The GRFP proposal needs "prior research" and "proposed research" sections.
These experiments are the prior research. The proposed research:
  - Extend to FP16 (ML-relevant precision)
  - Cross-generation comparison with Blackwell when available
  - Characterize LineAO-specific access patterns and connect to bandwidth measurements
  - Investigate whether compiler auto-vectorization exploits Ada's coalescing improvements
