# Experiment Log

One entry per experiment. Always write the hypothesis BEFORE running.
Record actual Nsight numbers. Newest entries at top.

---

## Template

```
### EXP-[N] — [Name]
**Date:** YYYY-MM-DD
**GPU:** RTX 4070 Super (Ada Lovelace AD104, 56 SMs)
**Driver / CUDA:** 
**ncu version:**

**Hypothesis:**
(What do you expect and why? Reference hypotheses.md if pre-written.)

**Setup:**
- Kernel:
- Data size / tier:
- Thread block config:
- Grid config:
- Iterations:

**Key ncu metrics:**
- l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum:
- lts__t_bytes_equiv_l1sectormiss_pipe_lsu_mem_global_op_ld.sum:
- sm__warps_active.avg.pct_of_peak_sustained_active:
- (others as relevant)

**Achieved bandwidth / GFLOPS:**
- Achieved: 
- % of peak:

**Does it match the hypothesis?**
(Yes / No / Partially — explain)

**Observations:**
(What surprised you? What needs explaining?)

**Open questions from this run:**
1.
2.

**Next experiment:**
(What does this result make you want to test?)

**Commit:**
```

---

## Experiments

*(Add below — newest at top)*

