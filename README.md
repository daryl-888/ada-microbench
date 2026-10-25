# Dissecting the NVIDIA Ada Lovelace Architecture via Microbenchmarking

A systematic microbenchmarking characterization of the NVIDIA Ada Lovelace architecture
(RTX 4070 Super, AD104) extending the Wong 2010 → Volkov 2010 → Jia 2018 lineage to
Ada Lovelace consumer hardware.

> **Work in progress:** no measurements collected yet. The CSV schemas in `results/`, the results sections in `paper/outline.md`, and `figures/` are scaffolds with placeholder values (e.g. `XX.X`) to be filled in with real data.

---

## Hardware

**GPU:** NVIDIA GeForce RTX 4070 Super  
**Architecture:** Ada Lovelace, AD104 die  
**SMs:** 56  
**CUDA cores:** 7168  
**Warps/SM (max):** 48  
**Shared memory/SM:** 100 KB  
**L2 cache:** 48 MB  
**Memory:** 12 GB GDDR6X  
**Memory bandwidth:** 504 GB/s (theoretical peak)  
**Host:** Linux, CUDA 12.x, Nsight Compute

---

## Research Lineage

| Year | Authors | Architecture | Contribution |
|------|---------|-------------|-------------|
| 2010 | Wong et al. (ISPASS) | Fermi (GTX 480) | Foundational GPU microbenchmarking method — cache latency, warp scheduler, memory bandwidth |
| 2010 | Volkov (GTC) | Fermi | Occupancy–ILP tradeoff: lower occupancy with more ILP can outperform high occupancy |
| 2018 | Jia et al. (arXiv) | Turing (RTX 2080 Ti) | Updated characterization for Turing — warp scheduler changes, 6MB L2, SM architecture |
| 2026 | This work | Ada Lovelace (RTX 4070 Super) | Ada Lovelace data point — 48MB L2, revised warp scheduler, AD104 consumer hardware |

**The key architectural delta from Turing → Ada Lovelace:** L2 cache grew from ~6 MB (Turing) to 48 MB (Ada). This invalidates any methodology that assumes 50 MB of data is sufficient to isolate GDDR6X bandwidth. It also changes the occupancy landscape because Ada's register file and warp scheduler were revised. Both changes are the subject of this work.

---

## Experiment 1 — Memory Coalescing Across Cache Tiers

### What it measures

GPU memory throughput as a function of access pattern (coalesced, stride-2, stride-16,
random) across all three tiers of Ada Lovelace's memory hierarchy:

- **L1 tier** (~100 KB) — data fits in L1 per-SM
- **L2 tier** (~10 MB) — data fits in Ada's 48 MB L2
- **GDDR6X tier** (~200 MB+) — data exceeds the 48 MB L2, isolating DRAM bandwidth

Results are reported as achieved bandwidth (GB/s) and as a percentage of theoretical
peak (504 GB/s).

### Kernels

| File | Access pattern |
|------|---------------|
| `benchmarks/exp1_memory_coalescing/coalesced.cu` | Sequential: thread i reads address i |
| `benchmarks/exp1_memory_coalescing/stride2.cu` | Thread i reads address 2i |
| `benchmarks/exp1_memory_coalescing/stride16.cu` | Thread i reads address 16i |
| `benchmarks/exp1_memory_coalescing/random.cu` | Thread i reads shuffled address |

### Methodology note — the 48 MB L2 problem

Previous microbenchmarking papers (Jia et al. 2018) used 50–100 MB working sets to
isolate DRAM bandwidth on Turing (6 MB L2). On Ada Lovelace (48 MB L2), a 50 MB
working set fits entirely in L2. Any benchmark using legacy data sizes on the 4070 Super
is measuring L2 bandwidth while reporting it as DRAM bandwidth.

**This experiment uses ≥200 MB working sets for the GDDR6X tier.** This is the
methodological correction for Ada Lovelace.

### Hypothesis

Coalesced access at the GDDR6X tier should approach theoretical peak bandwidth.
Stride-16 and random access should fall 30–60% below coalesced at the GDDR6X tier,
consistent with Jia et al.'s Turing results. At the L2 tier, the penalty for irregular
access should be substantially smaller — the 48 MB Ada Lovelace L2 absorbs access
pattern irregularity more gracefully than Turing's 6 MB L2, because there are far more
L2 cache lines available to absorb misses from scattered reads. At the L1 tier,
differences should be minimal.

If results show the L2 tier masks stride penalties entirely, that is itself a finding:
Ada's larger L2 hides inefficiency that was exposed on Turing.

---

## Experiment 2 — Occupancy vs ILP on Ada Lovelace

### What it measures

Achieved GFLOPS as a function of thread block size (32–512 threads/block) on matrix
multiply kernels. Reproducing Volkov's 2010 Fermi experiment on Ada Lovelace to find
where the occupancy–ILP crossover point has shifted in 16 years of architectural
evolution.

### Thread block configurations

| Threads/block | Warps/block | Occupancy (56 SM, 48 warps/SM max) |
|---|---|---|
| 32 | 2 | ~4% theoretical max per block |
| 64 | 4 | |
| 128 | 8 | |
| 256 | 16 | |
| 512 | 32 | |

### Files

| File | Description |
|------|-------------|
| `benchmarks/exp2_occupancy_ilp/matmul_sweep.cu` | Parametrized matmul kernel, sweeps block sizes 32–512 |
| `benchmarks/exp2_occupancy_ilp/ilp_variants.cu` | Explicit ILP variants — unrolled inner loops to test ILP at fixed occupancy |

### Hypothesis

Performance should peak at an intermediate thread block size, not at maximum occupancy
(512 threads/block). Based on Volkov's Fermi data, the peak likely falls in the
128–256 threads/block range. Ada Lovelace's larger register file compared to Turing
suggests the crossover may occur at lower occupancy than Jia's Turing results — more
registers per thread enable more ILP before spilling begins. The qualitative shape of
the Volkov curve (rise, peak, then plateau or decline) should be reproduced; the
crossover point's location is the open empirical question.

---

## Profiling

All kernels profiled with NVIDIA Nsight Compute (ncu).

```bash
ncu --metrics l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum,\
lts__t_bytes_equiv_l1sectormiss_pipe_lsu_mem_global_op_ld.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active \
--export results/<name> \
./<binary>
```

Achieved bandwidth is computed from:
```
bandwidth_GB_s = bytes_transferred / kernel_time_s / 1e9
pct_peak = bandwidth_GB_s / 504.0 * 100
```

Roofline model generated per kernel using `ncu --set roofline`.

---

## Build

Requires: CUDA Toolkit 12.x, `nvcc`, `sm_89` target (Ada Lovelace).

```bash
make all          # build all benchmarks
make exp1         # build exp1 coalescing kernels only
make exp2         # build exp2 occupancy kernels only
make clean        # remove build artifacts
```

---

## Run

```bash
./scripts/run_exp1.sh     # runs all exp1 kernels across three data tiers, saves ncu profiles to results/
./scripts/run_exp2.sh     # sweeps thread block sizes 32-512, saves ncu profiles to results/
python3 scripts/plot_results.py   # generates figures from CSV results
```

---

## Repository Layout

```
ada-microbench/
├── benchmarks/
│   ├── exp1_memory_coalescing/   — four access pattern kernels
│   └── exp2_occupancy_ilp/       — matmul sweep + ILP variants
├── scripts/                      — run scripts and plotting
├── results/                      — ncu profiles and CSV data (gitignored except .gitkeep)
├── figures/                      — generated plots
├── notes/                        — hypotheses, experiment log, observations
└── paper/                        — outline and references
```

---

## References

- Wong et al., "Demystifying GPU Microarchitecture through Microbenchmarking," ISPASS 2010
- Volkov, "Better Performance at Lower Occupancy," GTC 2010
- Jia et al., "Dissecting the Turing GPU Architecture through Microbenchmarking," arXiv 2018
- Chips and Cheese, "Microbenchmarking NVIDIA's RTX 4090," 2022 (informal; Ada Lovelace cache latency only)
