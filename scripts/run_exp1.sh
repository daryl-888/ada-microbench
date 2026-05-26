#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR/.."
RESULTS="$ROOT/results"
EXP1="$ROOT/benchmarks/exp1_memory_coalescing"

NCU=$(command -v ncu 2>/dev/null || echo "")
if [ -z "$NCU" ]; then
    echo "ERROR: ncu (Nsight Compute) not found. Add it to PATH."
    exit 1
fi

echo "=== Exp 1: Memory Coalescing ==="
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "Results → $RESULTS"
echo

PATTERNS=(coalesced stride2 stride16 random_access)
BINARIES=(coalesced stride2 stride16 random_access)
# Size in MB: ~100KB tier, ~10MB tier, ~256MB GDDR6X tier
SIZES=(0.1 10 256)
SIZE_LABELS=(L1 L2 GDDR6X)

for i in "${!BINARIES[@]}"; do
    BIN="${EXP1}/${BINARIES[$i]}"
    if [ ! -f "$BIN" ]; then
        echo "SKIP: $BIN not found (run 'make exp1' first)"
        continue
    fi

    for j in "${!SIZES[@]}"; do
        SIZE="${SIZES[$j]}"
        LABEL="${SIZE_LABELS[$j]}"
        TAG="exp1_${PATTERNS[$i]}_${LABEL}"

        echo "--- ${PATTERNS[$i]} | ${LABEL} tier (${SIZE} MB) ---"
        "$BIN" "$SIZE"

        echo "  → profiling with ncu..."
        $NCU \
            --metrics \
                l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum,\
lts__t_bytes_equiv_l1sectormiss_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum \
            --export "$RESULTS/${TAG}" \
            --force-overwrite \
            "$BIN" "$SIZE" 2>&1 | tail -5
        echo
    done
done

echo "=== Exp 1 complete. Profiles saved to $RESULTS/ ==="
