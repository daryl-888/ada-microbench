"""
Plot results for ada-microbench.

Run from repo root:
    python3 scripts/plot_results.py

Expected CSVs in data/:
  exp1_results.csv  — columns: pattern, tier, bw_gb_s, pct_peak
  exp2_results.csv  — columns: block_size, occupancy_pct, gflops

Fill those CSVs manually from ncu output after running the experiments.
See results/README.md for the column schemas.
"""

import csv
import os

DATA_DIR    = os.path.join(os.path.dirname(__file__), "..", "data")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")

# TODO: load exp1_results.csv, print a table, plot bar chart
#   - x-axis: memory tier (L1, L2, GDDR6X)
#   - bars: one per access pattern (coalesced, stride2, stride16, random)
#   - y-axis: % of 504 GB/s peak

# TODO: load exp2_results.csv, print a table, plot line chart
#   - x-axis: block_size (32, 64, 128, 256, 512)
#   - y-axis left: achieved GFLOPS
#   - y-axis right: occupancy %

def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    # TODO: implement above

if __name__ == "__main__":
    main()
