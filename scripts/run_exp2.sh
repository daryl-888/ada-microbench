#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR/.."
RESULTS="$ROOT/results"
EXP2="$ROOT/benchmarks/exp2_occupancy_ilp"

NCU=$(command -v ncu 2>/dev/null || echo "")
if [ -z "$NCU" ]; then
    echo "ERROR: ncu (Nsight Compute) not found. Add it to PATH."
    exit 1
fi

echo "=== Exp 2: Occupancy vs ILP ==="
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "Results → $RESULTS"
echo

# Occupancy sweep — matmul_sweep compiled separately for each block size
BLOCK_SIZES=(32 64 128 256 512)

echo "--- matmul occupancy sweep ---"
for BS in "${BLOCK_SIZES[@]}"; do
    BIN="${EXP2}/matmul_bs${BS}"
    if [ ! -f "$BIN" ]; then
        echo "  building matmul_sweep with BLOCK_SIZE=$BS..."
        nvcc -arch=sm_89 -O3 -lineinfo \
            -DBLOCK_SIZE=${BS} \
            -o "$BIN" \
            "${EXP2}/matmul_sweep.cu"
    fi

    echo "  BLOCK_SIZE=$BS"
    "$BIN"

    $NCU \
        --metrics \
            sm__warps_active.avg.pct_of_peak_sustained_active,\
sm__warps_eligible.avg.per_cycle_active,\
sm__ipc_execute.ratio_cycle,\
l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum \
        --export "$RESULTS/exp2_matmul_bs${BS}" \
        --force-overwrite \
        "$BIN" 2>&1 | tail -5
    echo
done

# ILP variants at fixed occupancy
ILP_FACTORS=(1 2 4 8)

echo "--- ILP variants (fixed 128 threads/block) ---"
for ILP in "${ILP_FACTORS[@]}"; do
    BIN="${EXP2}/ilp_f${ILP}"
    if [ ! -f "$BIN" ]; then
        echo "  building ilp_variants with ILP_FACTOR=$ILP..."
        nvcc -arch=sm_89 -O3 -lineinfo \
            -DILP_FACTOR=${ILP} \
            -o "$BIN" \
            "${EXP2}/ilp_variants.cu"
    fi

    echo "  ILP_FACTOR=$ILP"
    "$BIN"

    $NCU \
        --metrics \
            sm__warps_active.avg.pct_of_peak_sustained_active,\
sm__ipc_execute.ratio_cycle \
        --export "$RESULTS/exp2_ilp_f${ILP}" \
        --force-overwrite \
        "$BIN" 2>&1 | tail -5
    echo
done

echo "=== Exp 2 complete. Profiles saved to $RESULTS/ ==="
