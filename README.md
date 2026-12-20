# Muse Glimmer 1.5 (30B dense) on one RTX 3060 12 GB: 256K context, 17/18 objective quality, custom sm_86 CUDA kernel (+12.3% lossless decode)

Muse Glimmer 1.5 is a dense 30B model: 52 layers, hidden size 6656, FFN 19968, 32 heads / 2 KV heads (head_dim 128), vocab 202,048, with 39 sliding-window layers (window 2048) and 13 global layers. The profile in this repository runs the 11.14 GB IQ3_XXS GGUF with 262,144 tokens of context, CPU vision, and a custom `sm_86` MMVQ kernel on a single 12 GB RTX 3060, with 0 swap.

The fit is built from four pieces:

- `token_embd.weight` and the `mmproj` vision projector stay on the CPU; all 52 target transformer layers are on the GPU (`-ngl 99`).
- Hybrid KV cache: f16 for the 39 SWA layers (78 MiB constant total) and q4_0 for the 13 global layers (936 MiB at 256K, about 1,014 MiB of KV in total). This requires PR #35154 on top of the llama.cpp base commit.
- Zero-VRAM speculative decode with `--spec-type ngram-mod` (`n_min=0`, `n_max=32`): strong on code, modest on prose, no extra VRAM.
- A lossless `sm_86` CUDA patch (`patches/k3b-sm86-iq3xxs.patch`) for the `mul_mat_vec_q` kernels of `IQ3_XXS`, `IQ3_S` and `IQ2_S`: shared grid lookup tables, an exact nibble-to-byte sign mask formula, and a 40-register / 48-warp launch bound.

## Headline results

Hardware: RTX 3060 12 GB (`sm_86`, 335.8 GB/s read-only GDDR6, 327.3 GB/s measured D2D), 6c/12t Zen 4, 16 GB DDR5, 0 swap, local SSD.

| Stage | Configuration | Prose greedy (tok/s) | `xhigh` (tok/s) | Code greedy (tok/s) | Prefill 4K / 32K (tok/s) | Peak VRAM (MiB) | Quality |
|---|---|---:|---:|---:|---:|---:|---|
| G0 bring-up | IQ3_XXS, `-ngl 46`, no draft | 10.65 | 10.74 | not measured | 486 / 493 | 10,154 | functional probes pass |
| G2 all-GPU | IQ3_XXS, `-ngl 99 -ot token_embd.weight=CPU`, ngram-mod n16 | 35.20 | 21.90 | 146.24 | 587 / 556 | 11,406 | ngram-mod accept 83/38/96% |
| G4 256K | IQ3_XXS all-GPU, 256K `b1024/ub256`, ngram-mod n32, CPU mmproj | 41.34 | 22.27 | 201.99 | 579 / 554 | 12,014 | 17/18 |
| K3b (P3) | custom `sm_86` MMVQ kernel + 256K + ngram-mod n32 | 44.63 | 24.85 | 202.71 | 577 / 554 | 12,016 | 5/5 bit-identical |
| Live production (P5) | K3b + 256K + CPU mmproj + ngram-mod n32 | 34.89 | 24.52 | 162.20 | 554-579 | 12,016 | 17/18, vision PASS, 120K needle 3/3 |

Summary:

- `llama-bench tg128`: **23.68 tok/s** (+12.33% over the stock 21.08 tok/s control mean; 5 runs, interleaved control).
- Production server: **24.52-24.85 tok/s** at `xhigh` (+10.41% vs control 22.50 tok/s), **34.89-44.63 tok/s** prose greedy, **162.20-202.71 tok/s** code greedy.
- Cold prefill: **554-579 tok/s** at 4K/32K on the 256K profile. At 131K with `-b 2048 -ub 512` it reaches 599 / 572 tok/s.
- Peak VRAM: **12,000-12,016 MiB** across live tests, 0 swap, minimum available host memory 8.92 GiB. The configured ceiling is 12,150 MiB.
- Objective quality: **17/18** (`7/8` hard battery, `6/6` coding, `4/4` tools) at default `reasoning_effort=low`. At `medium`, the battery is `8/8` but two short tool caps truncate inside the reasoning channel, giving `16/18`.
- Vision: CPU `mmproj` PASS in 10.3-11.9 s (live tests: 10.965 s and 11.916 s), reply `(1) Red / (2) Blue / (3) 3060`.
- Long context: 120K cold needle **3/3** codes in final content (119,635 prompt tokens, 467.5 tok/s prefill, 265.5 s, `cache_prompt=false`).
- Exactness: **5/5** greedy outputs bit-identical (content and reasoning) to the stock `llama.cpp` build. The host enumeration test proves 720,896 sign checks + 65,536 dp4a-layout checks with 0 mismatches.

Full wave log from G0 through P5, including every rejected arm, is in [benchmarks/results.md](benchmarks/results.md).

## Hardware floor

- GPU: NVIDIA RTX 3060 12 GB, `sm_86`, 12,288 MiB. Measured read-only bandwidth 335.8 GB/s, D2D 327.3 GB/s, memory clock 7,301 MHz, power cap 170 W.
- CPU: 6 cores / 12 threads Zen 4 (Ryzen 5 7500F class). Six threads were used (`-t 6`).
- RAM: 16 GB DDR5 (15.25 GiB usable in the measured machine), 0 swap. Host RSS is kept below 13 GiB by leaving the input embedding and vision projector on the CPU.
- Storage: local SSD for the 11.14 GB model, the 1.66 GB mmproj and the build tree. The model is memory-mapped; no network share is involved in inference.
- Compute budget: decode is bandwidth-bound on one GPU; prefill is MMQ shared-memory bound. The 12 GB card is the hard floor for all-GPU layers, and 256K context only fits with `-b 1024 -ub 256` plus the hybrid SWA KV cache.

## Sources

All artifacts are public. Sizes are decimal GB, SHA256 values are exact.

| Artifact | Public source | Size | SHA256 |
|---|---|---:|---|
| `Muse-Glimmer-1.5-30B-IQ3_XXS.gguf` | https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF (file: https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf) | 11.14 GB (10,613.7 MiB) | `53393fa7715f5e9b02cc9a0e6fddbb0d2ee751bfe32563ebb28d2c0796e1f7ff` |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF (file: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf) | 1.66 GB (1,587.2 MiB) | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |
| `ggml-org/llama.cpp` base commit | https://github.com/ggml-org/llama.cpp/commit/e922afc6eaafefa3aafe1ef5a806643171b46841 | source | n/a |
| PR #35154, hybrid SWA KV cache (`--cache-type-k-swa` / `--cache-type-v-swa`) | https://github.com/ggml-org/llama.cpp/pull/35154 | patch | n/a |
| Custom `sm_86` MMVQ kernel patch | `patches/k3b-sm86-iq3xxs.patch` in this repository (applies to `ggml/src/ggml-cuda/mmvq.cu` at base `e922afc6`) | 9.9 kB | checked clean against `e922afc6` |
| `llama-swap` (optional server multiplexer) | https://github.com/mostlygeek/llama-swap | optional | n/a |

The model architecture metadata is from `meta-models/Muse-Glimmer-1.5-30B` (https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B). PR #35153 (Glimmer 1.5 vision and video support) is already merged in base `e922afc6`; PR #35154 adds the separate SWA KV cache types and must be cherry-picked or built from its branch.

## Build

Requirements: CUDA 12 toolkit with `nvcc` and `sm_86` support (12.4 was used), GCC 14, CMake 3.24+, and the usual build tools.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout e922afc6eaafefa3aafe1ef5a806643171b46841

# PR #35154: separate KV cache types for hybrid SWA layers
git fetch origin pull/35154/head:pr-35154
git cherry-pick pr-35154

# Custom sm_86 IQ3_XXS / IQ3_S / IQ2_S MMVQ kernel
git apply /path/to/muse-glimmer-1.5-rtx3060-12gb/patches/k3b-sm86-iq3xxs.patch

cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_NATIVE=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF
cmake --build build -j 6 --target llama-server llama-bench
```

Copy the resulting `llama-server`, `llama-bench` and shared libraries (`libggml*.so`, `libllama.so`, `libmtmd.so`) into `/opt/llama`, or run from `build/bin` with the matching `LD_LIBRARY_PATH`. `GGML_CUDA_F16` does not exist in this tree and `GGML_CUDA_FORCE_MMQ=ON` is a no-op on `sm_86` (MMQ is already selected for supported types); neither changes the result.

Download and verify the model files:

```bash
mkdir -p /models/muse-glimmer-1.5
curl -L -o /models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf \
  https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf
curl -L -o /models/muse-glimmer-1.5/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
sha256sum /models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf \
  /models/muse-glimmer-1.5/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
```

## Run

Exact `llama-server` command for the measured 256K profile:

```bash
/opt/llama/llama-server \
  -m /models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf \
  --mmproj /models/muse-glimmer-1.5/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --no-mmproj-offload --image-max-tokens 1024 \
  -ot token_embd.weight=CPU -ngl 99 \
  -c 262144 -b 1024 -ub 256 -fa on \
  -ctk q4_0 -ctv q4_0 \
  --cache-type-k-swa f16 --cache-type-v-swa f16 \
  --jinja \
  --chat-template-kwargs '{"reasoning_effort":"low"}' \
  --spec-type ngram-mod --spec-ngram-mod-n-min 0 --spec-ngram-mod-n-max 32 \
  -np 1 -t 6 --metrics \
  --alias muse-glimmer-1.5 \
  --host 127.0.0.1 --port 8139
```

Notes on the flags:

- `-b 1024 -ub 256` is required for 256K. The 256K arm with `-b 2048 -ub 512` exceeded the 12,150 MiB cap during load (12,154 MiB).
- `-ctk q4_0 -ctv q4_0` applies to the 13 global-attention layers; `--cache-type-k-swa f16 --cache-type-v-swa f16` keeps the 39 sliding-window layers in f16. This keeps total KV near 1,014 MiB at 256K.
- `-ot token_embd.weight=CPU` is kept for clarity. In this llama.cpp tree the input embedding is hardcoded to CPU anyway, and `--no-mmproj-offload` keeps the vision projector on the CPU too.
- `--spec-type ngram-mod --spec-ngram-mod-n-min 0 --spec-ngram-mod-n-max 32` gives zero-VRAM speculative decode. `n_max=32` was chosen for code throughput; `n_max=16` is slightly faster on prose and slower on code.

### Reasoning effort

The server sets the default to `low` with `--chat-template-kwargs '{"reasoning_effort":"low"}'`. In this model's template that renders `Reasoning strength: 8`. It is the best total score: at `low`, short tool calls (128-256 token caps) finish in final `content` instead of burning the whole budget inside `reasoning_content`, giving `6/6` coding and `4/4` tools (`17/18` total). At `medium` (`Reasoning strength: 32`), the battery is `8/8` but two tool checks truncate, giving `16/18`.

Per request, `"reasoning_effort": "xhigh"` still overrides the server default and renders `Reasoning strength: 512`. Verified with `/apply-template` and with live requests returning non-empty `reasoning_content` plus final `content`:

```bash
curl -s http://127.0.0.1:8139/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5",
    "messages": [{"role": "user", "content": "17 times 23"}],
    "reasoning_effort": "xhigh",
    "max_tokens": 4096
  }'
```

## Verify the kernel math

The sign-negation rewrite in the patch relies on every byte of `iq3xxs_grid`, `iq3s_grid` and `iq2s_grid` being non-zero and below 128/256, so `(v ^ 0xFF) + 1 == 256 - v` never carries across byte lanes. The host test enumerates every grid entry against every sign pattern and checks the exact nibble-to-byte mask formula, the K4 alternative select and the dp4a-layout dot product.

Tables are copied verbatim from `ggml/src/ggml-common.h` at the base commit into `tests/p3_iq*_grid.inc`.

```bash
g++ -O2 -std=c++20 tests/p3_sign_exactness.cpp -o /tmp/p3_sign_exactness
/tmp/p3_sign_exactness
```

Expected output:

```text
iq3xxs_grid  bytes=1024 min=  4 max= 62 zeros=0
iq3s_grid    bytes=2048 min=  1 max= 15 zeros=0
iq2s_grid    bytes=8192 min=  8 max= 43 zeros=0
PASS: 720896 exhaustive sign checks, 65536 dp4a-layout checks, all exact
```

End to end exactness was also checked on the GPU: 5 prompts at `temp=0`, `seed=42`, `reasoning_effort=low`, comparing stock `llama.cpp` (`ctl1`, `ctl2`) and the patched build. Content and reasoning SHA256 matched **5/5** in all pairings.

## Optional llama-swap config

`config/llama-swap.yaml` is a generic single-GPU configuration for `muse-glimmer-1.5` on `127.0.0.1:8139`, using `/opt/llama/llama-server` and `/models/muse-glimmer-1.5/...`. Edit the paths, then reload or start `llama-swap` with that file.

## What failed

These are the negative results from the same measurement loop. They are kept because each one closed a plausible lever.

- **IQ2_M + DFlash `INT4-Q4_K` draft (n8):** reached 41.46 tok/s prose greedy and 43.05 tok/s real-battery median, but quality dropped to **10/18** (11/18 with `b2048`) and peak VRAM was 11,998-12,142 MiB, only 8 MiB under the cap. Fast, but worse quality and too tight to promote.
- **DFlash `Q2_0` draft without calibration data:** the only no-calibration drafter small enough to fit beside all-GPU IQ3_XXS (757 MiB), but draft acceptance collapsed to **1.1%** at n8 (0.6-3.2% across modes), slowing decode to 11.0-11.5 tok/s. `llama-quantize` refused to produce `IQ3_XXS` or `IQ2_S` draft quants without a calibration set.
- **DFlash `Q3_K_S` with `-ngld 4`:** 16.5 tok/s prose greedy, 17.1 tok/s `xhigh`, 52.7 tok/s code, peak 12,044 MiB. Code acceptance was 91% but prose acceptance was only 19%, and verification overhead dominated. `-ngld 99` was not attempted because predicted peak was 12,445 MiB.
- **K4, 2-instruction sign negation:** cut the dominant `IQ3_XXS fused=1` SASS loop from **283 to 188 instructions** (-33.6%) at 40 registers and 0 spills, but switched to 24 `LDS.64` loads per loop against 16 `LDS` + 8 `LDS.U8` in K3b, a **+167% shared-memory read** per thread per loop. `sm_86` hit the LDS/shared-memory wall: `tg128` fell to **17.811 tok/s** (-24.8% vs K3b). Clocks were still at 1,792 MHz SM / 7,301 MHz memory / 169.7 W, so this was shared-memory bound, not clock or power bound.
- **M1 / M2, MMQ prefill shared-memory LUT:** M1 cached the grid and sign table in shared memory for prefill `load_tiles` and cut its SASS by 15.9% (254 to 240 registers, 0 spills), yet `pp4096` was **-0.06%** (flat) on the bench and `mul_mat_q<IQ3_XXS>` got 1.27% slower in `nsys`. M2 moved `ksigns` out of decode shared memory: `tg128` +0.25%, inside noise. Both prove prefill MMQ is shared-memory-bandwidth/latency bound, not instruction-issue bound.
- **Other rejected arms:** `ngram-map-k4v` (zero drafts on prose, 43% code acceptance), Q4_0 draft on IQ2_M (slower than INT4-Q4_K at every n), `-b 4096 -ub 1024` at 131K (+2.1-2.3% prefill but +292 MiB, does not fit at 256K), `GGML_CUDA_F16=ON` (flag does not exist in this tree), `GGML_CUDA_FORCE_MMQ=ON` (already default on `sm_86`), and CUDA graph disable/opt (-2.4% / -1.0%).

## Limits and caveats

- The 17/18 score is from a fixed 18-task harness: 8 hard battery tasks, 6 hidden-test coding tasks, 4 tool/serving checks. The single miss at `low` is the DP edit-cost task (`edit_cost('a','abc') = 6`, expected 4). Read it as a reproducible comparison point, not a universal benchmark.
- Decode on the dominant `IQ3_XXS` MMVQ kernel sustains **273.3 GB/s** effective (about 83.5% of the 327.3 GB/s D2D ceiling and 81% of the 335.8 GB/s read-only ceiling). The `Q5_K` output head reaches 341 GB/s. Further micro-optimization attempts (K4, M1, M2) all failed at the `sm_86` shared-memory/issue wall.
- Prefill is driven by `mul_mat_q<IQ3_XXS>` (74.0% of `pp4096` GPU time). It runs at 554-579 tok/s on the 256K profile, below the 750 tok/s INT8 MMQ ceiling because the MMQ path is shared-memory bound. No LUT/sign-ALU change moved it.
- The IQ3_XXS quantization has upstream KLD 0.0833 / PPL 3.147 (+5.5% PPL vs the reference). A higher-bit quant such as IQ3_S fits only by offloading layers or shrinking context, which lost more in speed and VRAM headroom than it gained.

## Repository layout

```text
README.md
LICENSE
config/llama-swap.yaml
patches/k3b-sm86-iq3xxs.patch
tests/p3_sign_exactness.cpp
tests/p3_iq2s_grid.inc
tests/p3_iq3s_grid.inc
tests/p3_iq3xxs_grid.inc
benchmarks/results.md
```
