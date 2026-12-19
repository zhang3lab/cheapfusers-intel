# rt/Makefile -- build the v1 async-Ulysses runtime.
CXX      ?= g++
CXXFLAGS ?= -O2 -g -std=c++17 -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
# Dependencies live under ../third_party (git submodules); oneDNN is built into
# ../build/onednn-ze by the top-level build.sh.
ONEDNN   ?= ../third_party/oneDNN
DNNL_BUILD ?= ../build/onednn-ze
DNNL_INC  = $(ONEDNN)/include $(DNNL_BUILD)/include
DNNL_LIB ?= $(DNNL_BUILD)/src
CINFBA   ?= ../third_party
BINS      = build/kernels

SRC   = src/rt.cpp src/l0.cpp src/gemm.cpp src/attn.cpp src/weights.cpp src/card.cpp src/real_io.cpp src/vae_weights.cpp src/vae_run.cpp src/vae_attn.cpp src/vae_decode.cpp src/audio_run.cpp src/audio_weights.cpp src/real.cpp src/real_pkg.cpp src/real_card.cpp src/real_main.cpp src/main.cpp
OBJ   = $(patsubst src/%.cpp,build/obj/%.o,$(SRC))

INCS  = -Isrc -I$(ONEDNN)/include -I$(DNNL_BUILD)/include -I$(ONEDNN)/third_party/level_zero/include -I$(CINFBA)
LIBS  = -L$(DNNL_LIB) -Wl,-rpath,$(abspath $(DNNL_LIB)) -ldnnl -lze_loader -lpthread -lz

all: build/rt build/pack_test build/attn_test build/attn_ck_test build/txrx_test build/pin_copy_test build/h3_ops_test build/real_io_test

build/obj/%.o: src/%.cpp $(wildcard src/*.h)
	@mkdir -p build/obj
	$(CXX) $(CXXFLAGS) $(INCS) -c $< -o $@

build/rt: $(OBJ)
	$(CXX) $(CXXFLAGS) $(OBJ) -o $@ $(LIBS)

build/pack_test: test/pack_test.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# attention zebin test benches (one head through Level Zero, no oneDNN)
build/attn_test: test/attn_test.cpp src/attn.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

build/attn_ck_test: test/attn_ck_test.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

# CPU fill rate of a pinned (zeMemAllocHost) buffer, i.e. the pin-ring producer
build/pin_copy_test: test/pin_copy_test.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

# the two H3 block kernels against a CPU reference
# is the plain oneDNN matmul's wrong row a race with the producer kernel?
build/plain_gemm_race: test/plain_gemm_race.cpp src/rt.cpp src/l0.cpp src/gemm.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# M1: VAE tokenizer + embedder + RoPE tables vs the fp32 reference
VAEHDRS = $(wildcard src/*.h)
build/vae_m1_test: test/vae_m1_test.cpp src/vae_weights.cpp src/real_io.cpp src/rt.cpp src/l0.cpp src/gemm.cpp $(VAEHDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# M3: one tile clip through 36 blocks + norm_out + proj_out + unpack
build/vae_m3_test: test/vae_m3_test.cpp $(VAEHDRS) src/vae_run.cpp src/vae_attn.cpp src/attn.cpp src/vae_weights.cpp src/real_io.cpp src/rt.cpp src/l0.cpp src/gemm.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# M4: the whole 192-frame video (28 tiles x 11 clips, host stitch)
build/vae_m4_test: test/vae_m4_test.cpp $(VAEHDRS) src/vae_decode.cpp src/vae_run.cpp src/vae_attn.cpp src/attn.cpp src/vae_weights.cpp src/audio_run.cpp src/audio_weights.cpp src/real_io.cpp src/rt.cpp src/l0.cpp src/gemm.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# RESEARCH §16.7: is one block bit-reproducible in-process, and in which stage not?
build/vae_det_test: test/vae_det_test.cpp src/vae_run.cpp src/vae_attn.cpp src/attn.cpp src/vae_weights.cpp src/real_io.cpp src/rt.cpp src/l0.cpp src/gemm.cpp $(VAEHDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# RESEARCH §16.9: the minimal, model-free version of the FFN handoff
# (our kernel writes A -> oneDNN GEMM reads A), random weights
build/vae_ffn_race: test/vae_ffn_race.cpp src/vae_weights.cpp src/real_io.cpp src/rt.cpp src/l0.cpp src/gemm.cpp $(VAEHDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# RESEARCH §16.8: per-block, per-buffer hashes plus the magnitude of every diff
build/vae_jit_probe: test/vae_jit_probe.cpp src/vae_run.cpp src/vae_attn.cpp src/attn.cpp src/vae_weights.cpp src/real_io.cpp src/rt.cpp src/l0.cpp src/gemm.cpp $(VAEHDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# norm coalesced-store variants vs the original kernels (bitwise)
build/vae_norm_v_test: test/vae_norm_v_test.cpp $(VAEHDRS) src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# M4-C: the audio VAE decoder (fp32 BigVGAN) vs the fp32 reference
build/vae_audio_test: test/vae_audio_test.cpp $(VAEHDRS) src/audio_run.cpp src/audio_weights.cpp src/real_io.cpp src/rt.cpp src/l0.cpp src/gemm.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# M2: one VAE transformer block on the card, stage by stage
build/vae_block_test: test/vae_block_test.cpp $(VAEHDRS) src/vae_weights.cpp src/real_io.cpp src/rt.cpp src/l0.cpp src/gemm.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# is the plain GEMM bit-reproducible run to run?
build/gemm_det_test: test/gemm_det_test.cpp src/rt.cpp src/l0.cpp src/gemm.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# can the denoiser's D128 kernel cover the VAE's attention (padded)?
build/vae_attn_prod_bench: test/vae_attn_prod_bench.cpp $(VAEHDRS) src/attn.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

# padded-D128 prod attention vs the naive f16 kernel, same q/k/v
build/vae_attn_prod_test: test/vae_attn_prod_test.cpp $(VAEHDRS) src/vae_attn.cpp src/attn.cpp src/real_io.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread -lz

# how fast is the VAE's full-attention kernel?
build/vae_attn_bench: test/vae_attn_bench.cpp $(VAEHDRS) src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

# f16 / bf16 / f32 matmul throughput for the VAE decoder's shapes
build/gemm_f16_bench: test/gemm_f16_bench.cpp $(VAEHDRS) src/rt.cpp src/l0.cpp src/gemm.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# are two dependent dispatches on one command list ordered? (the head norm pair)
build/head_norm_race: test/head_norm_race.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

# TODO_13: cinfba decode fused into rmsnorm/scale-shift and gated residual
build/adaln_fuse_bench: test/adaln_fuse_bench.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

# can the AdaLN projection move to the GPU as one pre-denoise GEMM?
build/adaln_gemm: test/adaln_gemm.cpp src/rt.cpp src/l0.cpp src/gemm.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# what limits the pinned weight ring? (full-size reservoir + the real fill pattern)
build/pin_ring_rate: test/pin_ring_rate.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

build/h3_ops_test: test/h3_ops_test.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

# .npy/.npz/safetensors readers against numpy-written files (no GPU, no oneDNN)
build/real_io_test: test/real_io_test.cpp src/real_io.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc $(filter %.cpp,$^) -o $@ -lz

# TX/RX overlap probe: can d2h and h2d run concurrently on two queues?
build/txrx_test: test/txrx_test.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

# attention zebin: the 9-argument `den` ABI.  D64 is the default VAE path;
# D128 is the fallback/A-B path.  The generator is the release submodule's
# prebuilt host tool; run `third_party/cheapattention-intel/build.sh` to rebuild
# it from its vendored nGEN.
PROD ?= ../third_party/cheapattention-intel/xe_hpg
attn-bins:
	@mkdir -p build/den build/den64
	cd $(PROD) && ./gen_prod $(abspath build/den)
	cd $(PROD) && ./gen_prod $(abspath build/den64) --d64

build/attn_stage_test: test/attn_stage_test.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

kernels: $(BINS)/pack_dg2.bin $(BINS)/vae_dg2.bin $(BINS)/audio_dg2.bin

$(BINS)/pack_dg2.bin: kernels/pack.cl
	@mkdir -p $(BINS)
	ocloc compile -file kernels/pack.cl -device dg2 -options "-cl-std=CL2.0" -out_dir $(BINS)

$(BINS)/audio_dg2.bin: kernels/audio.cl
	@mkdir -p $(BINS)
	ocloc compile -file kernels/audio.cl -device dg2 -options "-cl-std=CL2.0" -out_dir $(BINS)

$(BINS)/vae_dg2.bin: kernels/vae.cl
	@mkdir -p $(BINS)
	ocloc compile -file kernels/vae.cl -device dg2 -options "-cl-std=CL2.0" -out_dir $(BINS)

clean:
	rm -rf build/rt build/pack_test build/attn_test build/attn_ck_test build/txrx_test build/obj

.PHONY: all kernels clean
