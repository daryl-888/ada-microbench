# Results

This directory holds Nsight Compute profile reports (`.ncu-rep`) and timing logs.

`.ncu-rep` files are gitignored — too large for the repo. Store them locally.
After each experiment, extract the key metrics and record them in `data/exp1_results.csv`
and `data/exp2_results.csv`. Those CSVs are what gets committed.

## Extracting metrics from .ncu-rep

Open in Nsight Compute GUI, or use the CLI:

```bash
ncu --import results/exp1_coalesced_GDDR6X.ncu-rep \
    --print-details all \
    --csv > data/raw_exp1_coalesced_gddr6x.csv
```

## CSV schemas

**data/exp1_results.csv**
```
pattern,tier,bw_gb_s,pct_peak
coalesced,L1,XX.X,XX.X
coalesced,L2,XX.X,XX.X
coalesced,GDDR6X,XX.X,XX.X
stride2,L1,...
...
```

**data/exp2_results.csv**
```
block_size,occupancy_pct,gflops
32,XX.X,XX.X
64,XX.X,XX.X
128,XX.X,XX.X
256,XX.X,XX.X
512,XX.X,XX.X
```
