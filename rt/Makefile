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
QWEN_BIN  = $(BINS)/qwen_dg2.bin

SRC   = src/rt.cpp src/l0.cpp src/gemm.cpp src/attn.cpp src/weights.cpp src/card.cpp src/real_io.cpp src/h3_lora.cpp src/vae_weights.cpp src/vae_run.cpp src/vae_attn.cpp src/vae_decode.cpp src/audio_run.cpp src/audio_weights.cpp src/audio_encode.cpp src/vae_encode.cpp src/real.cpp src/real_pkg.cpp src/real_card.cpp src/real_main.cpp src/qwen3vl_common.cpp src/qwen3vl_pkg.cpp src/qwen3vl_vision.cpp src/qwen3vl_text.cpp src/gqa_attn.cpp src/h3_tokenizer.cpp src/h3_presentation.cpp src/h3_processor.cpp src/h3_media_pack.cpp src/h3_layout.cpp src/torch_rng.cpp src/h3_input_pack.cpp src/phase_encode.cpp src/main.cpp
OBJ   = $(patsubst src/%.cpp,build/obj/%.o,$(SRC))

INCS  = -Isrc -I$(ONEDNN)/include -I$(DNNL_BUILD)/include -I$(ONEDNN)/third_party/level_zero/include -I$(CINFBA)
LIBS  = -L$(DNNL_LIB) -Wl,-rpath,$(abspath $(DNNL_LIB)) -ldnnl -lze_loader -lpthread -lz -licuuc -licudata

all: build/rt build/qwen_ops_test build/gemm_test build/qwen3vl_cinfba_test build/qwen3vl_pkg build/qwen3vl_vision_test build/qwen3vl_text_test build/qwen3vl_encoder_test build/pack_test build/attn_test build/attn_ck_test build/txrx_test build/pin_copy_test build/h3_ops_test build/real_io_test build/pkg_test build/copy_bench build/vision_attn_bench build/vision_gather_bench build/allreduce_bench build/text_a2a_bench build/vae_encoder_test build/audio_encoder_test build/h3_frontend_test build/h3_layout_test build/h3_input_pack_test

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

# vision attention layer microbench: D72 heads padded to the H3 D128 kernel
build/vision_attn_bench: test/vision_attn_bench.cpp src/attn.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

# host-staged vision feature gather / text all-reduce microbenches
build/vision_gather_bench: test/vision_gather_bench.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

build/allreduce_bench: test/allreduce_bench.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

build/text_a2a_bench: test/text_a2a_bench.cpp src/rt.cpp src/l0.cpp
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

# native H3 ref2va layout/schedule/noise vs the Ref2VA fixture
build/h3_layout_test: test/h3_layout_test.cpp src/h3_layout.cpp src/torch_rng.cpp src/real_io.cpp $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# input pack: load the encode-phase pack and compare its layout/noise with the fixture
build/h3_input_pack_test: test/h3_input_pack_test.cpp src/h3_input_pack.cpp src/h3_layout.cpp src/torch_rng.cpp src/real_io.cpp $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# native H3 front-end: Qwen2 BPE tokenizer + presentation/mRoPE vs HF references
build/h3_frontend_test: test/h3_frontend_test.cpp src/h3_tokenizer.cpp src/h3_presentation.cpp src/h3_processor.cpp src/real_io.cpp $(wildcard src/*.h)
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

# P0-3: native FP32 video VAE encoder (oneDNN Conv3d) vs diffusers reference
build/vae_encoder_test: test/vae_encoder_test.cpp $(VAEHDRS) src/vae_encode.cpp src/vae_weights.cpp src/torch_rng.cpp src/real_io.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# P0-3: native FP32 audio VAE encoder vs diffusers
build/audio_encoder_test: test/audio_encoder_test.cpp $(VAEHDRS) src/audio_encode.cpp src/audio_weights.cpp src/real_io.cpp src/rt.cpp src/l0.cpp src/gemm.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# M2: one VAE transformer block on the card, stage by stage
build/vae_block_test: test/vae_block_test.cpp $(VAEHDRS) src/vae_weights.cpp src/real_io.cpp src/rt.cpp src/l0.cpp src/gemm.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# is the plain GEMM bit-reproducible run to run?
build/gemm_test: test/gemm_test.cpp src/rt.cpp src/l0.cpp src/gemm.cpp $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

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

build/qwen_gemm_det: test/qwen_gemm_det.cpp src/rt.cpp src/l0.cpp src/gemm.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

# TODO_20: Qwen3-VL per-token kernels (norms, GELU, vision/text RoPE, transposes)
build/qwen3vl_encoder_test: test/qwen3vl_encoder_test.cpp src/qwen3vl_vision.cpp src/qwen3vl_text.cpp src/qwen3vl_common.cpp src/qwen3vl_pkg.cpp src/gqa_attn.cpp src/gemm.cpp src/attn.cpp src/real_io.cpp src/rt.cpp src/l0.cpp $(wildcard src/*.h) $(QWEN_BIN)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

build/qwen3vl_text_test: test/qwen3vl_text_test.cpp src/qwen3vl_text.cpp src/qwen3vl_common.cpp src/qwen3vl_pkg.cpp src/gqa_attn.cpp src/gemm.cpp src/real_io.cpp src/rt.cpp src/l0.cpp $(wildcard src/*.h) $(QWEN_BIN)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

build/qwen3vl_vision_test: test/qwen3vl_vision_test.cpp src/qwen3vl_vision.cpp src/qwen3vl_common.cpp src/qwen3vl_pkg.cpp src/gemm.cpp src/attn.cpp src/real_io.cpp src/rt.cpp src/l0.cpp $(wildcard src/*.h) $(QWEN_BIN)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

build/qwen3vl_pkg: tools/qwen3vl_pkg.cpp src/qwen3vl_pkg.cpp src/qwen3vl_common.cpp src/real_io.cpp src/rt.cpp src/l0.cpp $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

build/qwen3vl_cinfba_test: test/qwen3vl_cinfba_test.cpp src/qwen3vl_common.cpp src/qwen3vl_pkg.cpp src/gemm.cpp src/real_io.cpp src/rt.cpp src/l0.cpp $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ $(LIBS)

build/qwen_ops_test: test/qwen_ops_test.cpp src/rt.cpp src/l0.cpp $(QWEN_BIN)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

# GQA attention operator: Level Zero dispatch of gqa_whole_def.bin + pack/unpack
build/gqa_attn_test: test/gqa_attn_test.cpp src/gqa_attn.cpp src/rt.cpp src/l0.cpp $(BINS)/gqa_pack_dg2.bin
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lpthread

# .npy/.npz/safetensors readers against numpy-written files (no GPU, no oneDNN)
build/real_io_test: test/real_io_test.cpp src/real_io.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc $(filter %.cpp,$^) -o $@ -lz

# TODO_19: package v2 identity / manifest / tag round-trip (no GPU/checkpoint)
build/pkg_test: test/pkg_test.cpp src/real_pkg.cpp src/real_io.cpp src/rt.cpp src/l0.cpp $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lz -lpthread

# per-card pinned H2D/D2H bandwidth; detects a narrow/slow PCIe link
build/copy_bench: test/copy_bench.cpp src/rt.cpp src/l0.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCS) $(filter %.cpp,$^) -o $@ -lze_loader -lz -lpthread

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

kernels: $(BINS)/pack_dg2.bin $(BINS)/vae_dg2.bin $(BINS)/vae_enc_dg2.bin $(BINS)/audio_dg2.bin $(BINS)/gqa_pack_dg2.bin $(QWEN_BIN)

# GQA head-major packing kernels (the GQA attention zebin itself lives in the
# cheapattention release: release/xe_hpg/out_gqa/gqa_whole_def.bin).
$(BINS)/gqa_pack_dg2.bin: kernels/gqa_pack.cl
	@mkdir -p $(BINS)
	ocloc compile -file kernels/gqa_pack.cl -device dg2 -options "-cl-std=CL2.0" -out_dir $(BINS)

$(QWEN_BIN): kernels/qwen.cl
	@mkdir -p $(BINS)
	ocloc compile -file kernels/qwen.cl -device dg2 -options "-cl-std=CL2.0" -out_dir $(BINS)

$(BINS)/pack_dg2.bin: kernels/pack.cl
	@mkdir -p $(BINS)
	ocloc compile -file kernels/pack.cl -device dg2 -options "-cl-std=CL2.0" -out_dir $(BINS)

$(BINS)/audio_dg2.bin: kernels/audio.cl
	@mkdir -p $(BINS)
	ocloc compile -file kernels/audio.cl -device dg2 -options "-cl-std=CL2.0" -out_dir $(BINS)

$(BINS)/vae_dg2.bin: kernels/vae.cl
	@mkdir -p $(BINS)
	ocloc compile -file kernels/vae.cl -device dg2 -options "-cl-std=CL2.0" -out_dir $(BINS)

$(BINS)/vae_enc_dg2.bin: kernels/vae_enc.cl
	@mkdir -p $(BINS)
	ocloc compile -file kernels/vae_enc.cl -device dg2 -options "-cl-std=CL2.0" -out_dir $(BINS)

clean:
	rm -rf build/rt build/qwen_ops_test build/gemm_test build/qwen3vl_cinfba_test build/qwen3vl_pkg build/qwen3vl_vision_test build/qwen3vl_text_test build/qwen3vl_encoder_test build/qwen_gemm_det build/pack_test build/attn_test build/attn_ck_test build/txrx_test build/obj build/vision_attn_bench build/vision_gather_bench build/allreduce_bench build/text_a2a_bench build/vae_encoder_test build/audio_encoder_test build/h3_frontend_test build/h3_layout_test build/h3_input_pack_test

.PHONY: all kernels clean
