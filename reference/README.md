# Reference Implementations

Full working implementations of every kernel. Use these when you're stuck —
not before you've tried. The point is to write these yourself.

Order of difficulty:
1. `exp1/coalesced.cu` — start here, simplest kernel
2. `exp1/stride2.cu` — same structure, different index calculation
3. `exp1/stride16.cu` — same
4. `exp1/random.cu` — adds the CPU shuffle + indirect load
5. `exp2/matmul_sweep.cu` — introduces compile-time BLOCK_SIZE param
6. `exp2/ilp_variants.cu` — most complex, introduces #pragma unroll + ILP_FACTOR
