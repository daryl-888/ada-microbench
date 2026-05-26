# Hypotheses

Write these BEFORE running any experiments. The point is not to be right —
it is to force you to understand the mechanism before you see the data.
A wrong hypothesis with a good explanation is more valuable than a correct
guess with no reasoning.

---

## Experiment 1 — Memory Coalescing Across Cache Tiers

### Mechanism recap

A CUDA warp consists of 32 threads. When those threads issue memory reads,
the hardware checks whether the 32 addresses fall within the same 128-byte
cache line sector. If they do, one transaction services all 32 threads. If
they don't — because threads are reading non-consecutive addresses — multiple
transactions are needed, and the bandwidth per unit of useful data drops.

Ada Lovelace's L2 cache is 48 MB, compared to ~6 MB on Turing (Jia 2018).
This is not just a bigger cache — it changes the experimental methodology.
Any working set under ~48 MB that "should" be testing GDDR6X bandwidth is
actually testing L2 bandwidth on Ada Lovelace. Previous benchmarks did not
account for this.

### Hypothesis

**At the GDDR6X tier (>200 MB working set):**
Coalesced access should approach the 504 GB/s theoretical bandwidth peak —
probably 70–90% of peak, accounting for hardware overhead. Stride-2 should
fall to roughly 50% because only half the bytes in each fetched cache line
are used. Stride-16 should fall to ~6–12% — each warp of 32 threads spans
32 × 64 = 2048 bytes, touching ~16 separate 128-byte lines where only 4 bytes
per line are actually used. Random access should be comparable to or worse than
stride-16.

**At the L2 tier (~10 MB working set):**
The penalty for irregular access should be substantially smaller than at the
GDDR6X tier. The L2 is large enough and fast enough that even scattered reads
hit cached data much of the time. The 48 MB L2 absorbs irregular access more
gracefully than the 6 MB Turing L2 — which means Ada Lovelace effectively
hides access pattern inefficiency that was exposed on Turing. The difference
between coalesced and stride-16 at L2 tier should be ≤ 30%, compared to
potentially 5–10× at the GDDR6X tier.

**At the L1 tier (~100 KB working set):**
Access pattern should have minimal effect. L1 latency is so low (~5 cycles)
and bandwidth is so high that all four patterns should perform similarly.
Any visible difference is likely due to warp divergence in the random case,
not bandwidth.

**Interesting failure mode to watch for:**
If stride-2 at GDDR6X performs close to coalesced, the hardware prefetcher
may be detecting the regular pattern and pre-fetching adjacent sectors.
Ada Lovelace's prefetcher is more aggressive than Turing's. If this happens,
it is worth reporting — it means real-world stride-2 code may be less punished
on Ada than the theoretical sector utilization model predicts.

---

## Experiment 2 — Occupancy vs ILP on Ada Lovelace

### Mechanism recap

Each SM on the RTX 4070 Super can house up to 48 warps simultaneously.
"Occupancy" is the fraction of that maximum that is actually scheduled.
High occupancy allows the warp scheduler to hide memory latency — while one
warp waits for a cache miss, another warp runs.

Volkov (2010) showed that for compute-heavy kernels, this logic breaks down
past a certain point. More warps per SM means fewer registers per warp (the
register file is shared). When a warp runs out of registers, the compiler
spills data to local memory (which hits L1/L2). That spilling serializes
what would otherwise be parallel computation — ILP (instruction-level
parallelism) within a warp drops, and performance degrades despite high
occupancy.

Volkov's Fermi result: peak GFLOPS occurred at roughly 25–50% occupancy,
not at 100%. The crossover point has likely shifted on Ada Lovelace because:
(a) Ada Lovelace's register file per SM is larger, (b) the warp scheduler
is different, (c) the 48 MB L2 changes the cost of register spills.

### Hypothesis

Peak GFLOPS on Ada Lovelace should occur at an intermediate thread block
size — most likely 128 or 256 threads/block, not at 512 (maximum occupancy).

Reasoning: at 512 threads/block, each block uses the most SM resources,
potentially triggering register spilling. At 32 threads/block (minimum), the
SM is nearly idle and cannot hide any memory latency. The sweet spot is where
registers per thread are high enough for ILP without spilling, and there are
enough warps to hide L1/L2 latency.

**Predicted GFLOPS curve shape:**
```
Block size:  32     64     128     256     512
GFLOPS:      low → rises → peaks → flat/decline → decline
```

**Where the crossover has moved:**
Jia et al. found the Turing crossover around 128–256 threads/block.
Ada Lovelace has a larger register file and different scheduler, so the
crossover may shift slightly toward larger block sizes — meaning Ada can
tolerate more occupancy before register pressure hurts it. If true, this
is a positive architectural improvement for high-occupancy workloads.

**If the curve is flat across 128–512:**
Ada's 48 MB L2 may be absorbing register spills cheaply enough that the
penalty is hidden. This would be an interesting finding — it suggests that
the occupancy-register tradeoff that Volkov identified is partially mitigated
by Ada's large L2, which buffers spilled registers at L2 speed rather than
GDDR6X speed.

**If performance peaks at 32 threads/block:**
Something is wrong — likely the kernel is not compute-bound at all at that
config, and the result is measuring launch overhead or an incorrectly-bounded
loop. Debug before interpreting.
