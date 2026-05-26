NVCC     := nvcc
ARCH     := -arch=sm_89
CFLAGS   := -O3 -lineinfo
NVCCFLAGS := $(ARCH) $(CFLAGS)

EXP1_DIR := benchmarks/exp1_memory_coalescing
EXP2_DIR := benchmarks/exp2_occupancy_ilp

EXP1_BINS := $(EXP1_DIR)/coalesced \
             $(EXP1_DIR)/stride2 \
             $(EXP1_DIR)/stride16 \
             $(EXP1_DIR)/random_access

EXP2_BINS := $(EXP2_DIR)/matmul_sweep \
             $(EXP2_DIR)/ilp_variants

.PHONY: all exp1 exp2 clean

all: exp1 exp2

exp1: $(EXP1_BINS)

exp2: $(EXP2_BINS)

$(EXP1_DIR)/coalesced: $(EXP1_DIR)/coalesced.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

$(EXP1_DIR)/stride2: $(EXP1_DIR)/stride2.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

$(EXP1_DIR)/stride16: $(EXP1_DIR)/stride16.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

$(EXP1_DIR)/random_access: $(EXP1_DIR)/random.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

$(EXP2_DIR)/matmul_sweep: $(EXP2_DIR)/matmul_sweep.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

$(EXP2_DIR)/ilp_variants: $(EXP2_DIR)/ilp_variants.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

clean:
	rm -f $(EXP1_BINS) $(EXP2_BINS)
