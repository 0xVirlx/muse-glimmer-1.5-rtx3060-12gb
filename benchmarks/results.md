# Muse Glimmer 1.5 on RTX 3060 12 GB: full measurement log (G0 through P5)

This is the sanitized measurement log behind the README. It covers the bring-up waves G0 through G4, production promotion G6, and the CUDA kernel waves P1 through P5. All runs are on one RTX 3060 12 GB (`sm_86`, 12,288 MiB, 335.8 GB/s read-only, 327.3 GB/s measured D2D, 170 W cap), 6c/12t Zen 4, 16 GB DDR5, 0 swap, local SSD.

Paths are generic: `/opt/llama/llama-server`, `/models/muse-glimmer-1.5/`. Model files: `Muse-Glimmer-1.5-30B-IQ3_XXS.gguf` (11.14 GB), `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (1.66 GB). Engine: `llama.cpp` base `e922afc6` + PR #35154 + custom kernel patch (`patches/k3b-sm86-iq3xxs.patch`).

Protocol unless stated otherwise:

- Decode from `usage.completion_tokens / wall` and server `predicted_per_second`, medians over 6 samples x 256 tokens (G0 used 4-5 samples as noted).
- Prose greedy uses `temp=0`. Stress mode uses `temp=1.0` with `reasoning_effort=xhigh`. Code mode uses a refactor prompt with greedy decode.
- Cold prefill uses `cache_prompt=false` and a unique `/tokenize`-matched prompt.
- VRAM cap 12,150 MiB, host RSS below 13 GiB, available memory above 1.5 GiB, 0 swap. Peak VRAM was sampled every 0.2-0.5 s.
- `ngram-mod` acceptance is from exact `/metrics` deltas: proposed / accepted tokens, draft rounds, accept %, accepted tokens per round.

## Wave G0: bring-up and staged VRAM fit

Engine at G0: stock build 13499 on the same base. Goal: fit the model, prove xhigh reasoning marker, tool call parsing, and CPU vision, without exceeding 12,150 MiB.

### G0a: target alone, `-ngl 46`

Flags: `-m Muse-Glimmer-1.5-30B-IQ3_XXS.gguf -ot token_embd.weight=CPU -ngl 46 -c 131072 -b 1024 -ub 256 -fa on -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16 --jinja -np 1 -t 6 --metrics`.

| Metric | Value |
|---|---:|
| Load time | 14.34 s |
| VRAM rest / peak | 10,134 / 10,154 MiB |
| Host RSS peak | 9.19 GiB |
| Available memory min | 12.49 GiB |
| Swap | 0 |
| Greedy prose 4x256 median | 10.646 tok/s (mean 10.626) |
| `xhigh` prose 4x256 median | 10.735 tok/s (mean 10.723) |
| Cold prefill 4K / 16K | 486.25 / 493.17 tok/s |
| `xhigh` marker | `Reasoning strength: 512` present |
| Tool call probe | parsed `record_probe`, arguments `{"city": "Madrid", "unit": "celsius"}`, `low` effort, 1024 token budget |

First tool attempt with a 128-token cap stopped inside reasoning before the call; `low` effort with 1024 tokens fixed the probe.

### G0b: DFlash-2 Q4_0 draft sweep

Flags: `-ngl 42 -ngld 99 --spec-type draft-dflash --spec-draft-n-max 15`, then `-ngl 44/45/46`.

| Arm | Load s | VRAM rest / peak (MiB) | Greedy tok/s | Draft proposed / accepted | Token accept % |
|---|---:|---:|---:|---:|---:|
| G0b `-ngl 42` | 6.78 | 11,050 / 11,142 | 7.282 | 10,436 / 1,203 | 11.53 |
| G0b `-ngl 44` | 7.06 | 11,406 / 11,464 | 8.717 | 3,937 / 492 | 12.50 |
| G0b `-ngl 45` | 3.03 | 11,588 / 11,646 | 9.402 | 3,912 / 492 | 12.58 |
| G0b `-ngl 46` | 3.00 | 11,804 / 11,870 | 10.132 | 4,044 / 483 | 11.94 |

Findings: DFlash Q4_0 at `n_max=15` accepted only 11-13% of draft tokens. Even at `-ngl 46` it was slower than target alone (10.13 vs 10.65-10.74 tok/s). Acceptance was the bottleneck, not VRAM. Cold prefill on G0b `-ngl 42` was 441 / 440 tok/s (4K / 32K).

### G0c: CPU vision with `-ngl 46`

Flags: G0b `-ngl 46` + `--mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --no-mmproj-offload --image-max-tokens 1024`.

| Metric | Value |
|---|---:|
| Load time | 5.84 s |
| VRAM rest / peak | 11,804 / 11,872 MiB |
| Host RSS peak | 4.72 GiB |
| Greedy decode | 10.225 tok/s |
| Custom image probe | PASS: `(1) Red / (2) Blue / (3) 3060`; image-dependent, text control empty |
| Vision gate | PASS, 52.9 s at default xhigh settings |

## Wave G2: all-GPU target and speculative sweep

Engine: stock build 13499. Goal: move all 52 target layers to GPU (`-ngl 99 -ot token_embd.weight=CPU`) and sweep drafts and ngram-mod. Latency in G0 had been dominated by 6 CPU layers; all-GPU was the expected two-times jump.

### All arms

| Arm | VRAM rest / peak (MiB) | Prose greedy (tok/s) | `xhigh` (tok/s) | Code greedy (tok/s) | Accept (greedy/xhigh/code) |
|---|---:|---:|---:|---:|---|
| G2a IQ3_XXS all-GPU, no draft | 11,388 / 11,402 | 21.287 | 21.130 | not measured | n/a |
| **G2b IQ3_XXS all-GPU + ngram-mod n16** | 11,388 / 11,406 | **35.201** | **21.896** | **146.240** | 83.02 / 38.10 / 96.51% |
| G2c IQ3_XXS + dflash Q2_0 n4 | 12,030 / 12,068 | 12.652 | 12.722 | 13.073 | 2.07 / 2.17 / 3.16% |
| G2c IQ3_XXS + dflash Q2_0 n8 | 12,030 / 12,088 | 11.238 | 11.139 | 11.462 | 1.12 / 1.02 / 1.51% |
| G2c IQ3_XXS + dflash Q2_0 n15 | 12,030 / 12,078 | 10.965 | 11.111 | 11.477 | 0.60 / 0.65 / 0.98% |
| G2d IQ2_M all-GPU, no draft | 10,150 / 10,164 | 21.003 | 20.999 | not measured | n/a |
| G2d IQ2_M + INT4-Q4_K n4 | 12,066 / 12,134 | 36.838 | 29.959 | 41.433 | 57.59 / 40.89 / 68.88% |
| G2d IQ2_M + INT4-Q4_K n8 | 12,066 / 12,142 | 41.458 | 29.492 | 51.403 | 39.03 / 24.53 / 50.29% |
| G2d IQ2_M + INT4-Q4_K n15 | 12,066 / 12,142 | 38.323 | 29.674 | 64.231 | 20.61 / 14.18 / 35.15% |
| G2d IQ2_M + Q4_0 n4 | 11,822 / 11,890 | 34.844 | 28.605 | 34.418 | 51.53 / 39.99 / 53.50% |
| G2d IQ2_M + Q4_0 n8 | 11,822 / 11,898 | 30.417 | 26.694 | 38.669 | 26.44 / 22.83 / 37.44% |
| G2d IQ2_M + Q4_0 n15 | 11,822 / 11,898 | 30.152 | 27.008 | 42.394 | 14.60 / 12.31 / 23.97% |

Also trialed: IQ3_XXS + `dflash Q2_K` n4 hit 12,238 MiB during load and tripped the VRAM cap, so it was not run; `dflash Q3_K_S` was larger and skipped. `draft-dflash` and `draft-dflash2` measured identically for this model (same implementation path, zero VRAM difference).

### Prefill batch

| Arm | Cold 4K (tok/s) | Cold 32K (tok/s) | Peak VRAM (MiB) |
|---|---:|---:|---:|
| G2a IQ3_XXS all-GPU, `b1024 ub256` | 581.58 | 555.86 | 11,402 |
| G2e IQ3_XXS all-GPU, `b1024 ub256` | 587.20 | 555.59 | 11,394 |
| G2e IQ3_XXS all-GPU, `b2048 ub512` | 599.09 (+2.0%) | 571.81 (+2.9%) | 11,502 |
| G2d IQ2_M all-GPU, no draft | 499.23 | 480.38 | 10,164 |
| G2d IQ2_M + INT4-Q4_K n8 | 488.70 | 473.90 | 12,142 |
| G2d IQ2_M + Q4_0 n8 | 487.12 | 474.51 | 11,898 |

### Findings (G2)

1. All-GPU 52/52 is a real 2.0 times jump: 21.29 tok/s greedy vs 10.65 at `-ngl 46`, with peak VRAM 11,402 MiB.
2. `ngram-mod` is the standout zero-VRAM win: 35.20 prose greedy (+65%), 146.24 code greedy (6.9 times), 83.0% / 96.5% token acceptance, at only 11,406 MiB peak.
3. IQ3_XXS cannot afford a usable DFlash drafter. `Q2_K` does not fit, `Q3_K_S` is larger, and `Q2_0` (757 MiB) fits at 12,088 MiB peak but acceptance is 0.6-3.2%, making decode slower than no draft.
4. Official QAD `INT4-Q4_K` on IQ2_M is the best DFlash result (41.46 greedy / 51.40 code at n8, 64.23 code at n15) but peaks at 12,134-12,142 MiB, only 8 MiB under the cap. `Q4_0` is safer on VRAM (11,890-11,898 MiB) and slower.
5. IQ2_M alone and IQ3_XXS alone are both about 21.0 tok/s all-GPU; IQ2_M uses 1,238 MiB less VRAM but has about 14% slower prefill.
6. `ngram-mod` ignores `--spec-draft-n-max` in this build; the effective limits are `--spec-ngram-mod-n-min` and `--spec-ngram-mod-n-max` (defaults 48/64), so n16 and n32 were set explicitly.

## Wave G3: quality gate, real battery, and draft speed probe

Goal: measure objective quality on the exact harness (8-task battery, 6 coding tasks, 4 tool checks = 18), 100K needle, cold 120K needle, and the DFlash Q3_K_S speed probe.

### Objective quality summary

| Arm | Flags | VRAM rest / peak (MiB) | Battery | Coding | Tools | Total /18 | Needle |
|---|---|---:|---:|---:|---:|---:|---|
| G3a IQ3_XXS all-GPU + ngram-mod n16 | c131072 b2048 ub512 q4_1 | 11,490 / 11,516 | 8/8 | 4/6 | 0/4 | 12/18 | 100K PASS; 120K 3/3 |
| G3b IQ2_M all-GPU + INT4-Q4_K n8 | c98304 b2048 ub512 q4_0 | 12,064 / 12,126 | 7/8 | 3/6 | 1/4 | 11/18 | skipped |
| G3b-safe IQ2_M all-GPU + INT4-Q4_K n8 | c98304 b1024 ub256 q4_0 | 11,948 / 11,998 | 6/8 | 3/6 | 1/4 | 10/18 | skipped |
| Reference 35B MoE baseline | production profile | n/a | 7/8 | 5/6 | 4/4 | 16/18 | n/a |

The exact commands used the model's default reasoning effort (`xhigh`, `Reasoning strength: 512`), so short coding and tool caps (3500, 128, 256 tokens) were consumed by `reasoning_content`, leaving empty final content. The failures were budget failures on completed reasoning, not wrong answers in completed responses; the 17/18 result in G4 below fixes the default to `low`.

### G3a speed and needle detail (IQ3_XXS + ngram-mod n16, b2048 ub512)

| Metric | Value |
|---|---:|
| VRAM rest / peak | 11,490 / 11,516 MiB |
| Prose greedy 6x256 median | 40.535 tok/s (server 41.326) |
| Prose `xhigh` 6x256 median | 22.553 tok/s (server 22.733) |
| Code greedy 6x256 median | 145.792 tok/s (server 157.364) |
| ngram-mod accept greedy / xhigh / code | 84.22 / 35.66 / 96.51% |
| accepted per round | 12.23 / 5.50 / 15.01 |
| Cold prefill 4K / 32K | 593.94 / 571.33 tok/s |
| 100K needle | PASS |
| 120K cold needle | prompt 119,624 tokens, 259.2 s, TTFT 249.3 s, 479.9 tok/s prefill, 132 completion tokens, 3/3 codes in content |

### G3b real-battery decode (IQ2_M + INT4-Q4_K n8, c98304)

Parsed from server timing lines across the actual quality requests, not a synthetic loop.

| Run | VRAM rest / peak (MiB) | Requests | Decode median / mean / min / max | Decode tokens | Prefill median |
|---|---:|---:|---|---:|---:|
| b2048 ub512 | 12,064 / 12,126 | 19 | 42.72 / 44.39 / 32.47 / 65.55 | 33,781 | 308.6 |
| b1024 ub256 | 11,948 / 11,998 | 18 | 43.05 / 44.11 / 33.36 / 63.82 | 32,762 | 323.7 |

### G3c DFlash Q3_K_S speed probe (`-ngld 4`, n8, c65536 b1024 ub256 q4_0)

| Metric | Value |
|---|---:|
| VRAM rest / peak | 11,986 / 12,044 MiB |
| Prose greedy | 16.529 tok/s |
| Prose `xhigh` | 17.071 tok/s |
| Code greedy | 52.721 tok/s |
| Accept greedy / xhigh / code | 19.12 / 19.01 / 91.06% |
| Draft tokens per round | 7.89 / 7.91 / 7.94 |

`-ngld 99` was skipped by headroom rule: free 244 MiB at rest, predicted peak 12,445 MiB.

## Wave G4: 256K context, ngram-mod n32, and production quality

Goal: choose the zero-VRAM spec config (`n_max=16` vs `n_max=32` vs `ngram-map-k4v`), measure 256K fit, and rerun quality with CPU vision and explicit default effort.

### G4a spec and 256K fit sweep (IQ3_XXS all-GPU)

Base flags: `-ngl 99 -ot token_embd.weight=CPU -c 131072 -fa on -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16 --jinja -np 1 -t 6 --metrics` unless overridden.

| Arm | Key flags | VRAM rest / peak (MiB) | Prose greedy | `xhigh` | Code greedy | Accept (greedy/xhigh/code) | Cold prefill 4K / 32K | Geo-mean wall |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Control | ngram-mod n16, b2048 ub512 | 11,490 / 11,514 | 35.788 | 21.998 | 146.629 | 83.02 / 38.10 / 96.51% | 595.14 / 572.08 | 48.691 |
| **Arm 1** | **ngram-mod n32** | 11,490 / 11,514 | 32.190 | 21.789 | **202.612** | 66.50 / 25.62 / 96.03% | 593.94 / 571.47 | **52.184** |
| Arm 2 | `--spec-type ngram-map-k4v` | 11,490 / 11,512 | 20.905 | 20.909 | 22.325 | 0 drafts on prose; 43.35% code | 595.07 / 571.38 | 21.369 |
| Arm 3 | control + `-b 4096 -ub 1024` | 11,772 / 11,806 | 35.059 | 21.824 | 146.042 | 83.02 / 38.10 / 96.51% | **607.64 / 585.46** | 48.217 |
| Arm 4a | 256K q4_0/q4_0 b2048 ub512 + n32 | FAIL fit: 12,154 MiB > 12,150 | n/a | n/a | n/a | n/a | n/a | n/a |
| **Arm 4b** | **256K q4_0/q4_0 b1024 ub256 + n32** | **11,996 / 12,014** | 41.337 | 22.269 | 201.985 | 70.45 / 24.52 / 96.03% | 579.42 / 554.34 | 57.043 |

Acceptance detail for the non-map arms:

- Control: greedy 736/611/46 rounds (13.28 accepted/round, 16.0 draft/round); xhigh 336/128/21; code 1,462/1,411/94.
- Max32: greedy 800/532/25 (21.28 accepted/round, 32.0 draft/round); xhigh 480/123/15; code 1,512/1,452/53 (27.40 accepted/round).
- 256K arm 4b: greedy 1,049/739/33 (70.45%); xhigh 571/140/18 (24.52%); code 1,512/1452/53 (96.03%). Peak host RSS 10.04 GiB, min available memory 12.42 GiB, swap 0.

Findings: `n_max=32` wins the geometric mean (+7.2% over n16) because code jumps +38.2% (202.6 vs 146.6 tok/s) while prose greedy drops -10.0% and xhigh is flat. `ngram-map-k4v` is rejected (zero drafts on prose). 256K needs `b1024 ub256`; the `b2048 ub512` arm goes 4 MiB over the cap during load.

### G4b quality, tools, vision, and session (IQ3_XXS all-GPU + ngram-mod n32 + CPU mmproj)

Base config at 131K: `-c 131072 -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16 -b 2048 -ub 512 --jinja -np 1 -t 6 --metrics`, plus `--mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --no-mmproj-offload --image-max-tokens 1024`.

| Run | Default effort | VRAM rest / peak (MiB) | Battery | Coding | Tools | Total /18 | Vision | Per-request xhigh | Session cache |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| G4b-medium | medium (32) | 11,490 / 11,508 | **8/8** | **6/6** | 2/4 | **16/18** | PASS 25.1 s | PASS (32 -> 512) | 1,485 |
| **G4b-low** | **low (8)** | 11,490 / 11,508 | **7/8** | **6/6** | **4/4** | **17/18** | **PASS 10.3 s** | PASS (8 -> 512) | 1,485 |

- G4b-low is the chosen production default: only battery miss is DP edit cost (`edit_cost('a','abc') = 6`, expected 4); all 6 coding tasks and all 4 tool checks pass; 100K needle PASS. Vision reply `(1) Red (2) Blue (3) 3060`.
- G4b-medium fails the two shortest tool checks: `tool_role_roundtrip` (max 128 tokens) and `structured_json` (max 256 tokens) exhaust their caps in `reasoning_content` and return empty final content.
- Per-request override proof: `/apply-template` with no effort field renders `Reasoning strength: 8` at default low and `32` at default medium; posting `"reasoning_effort": "xhigh"` renders `Reasoning strength: 512` in both runs, and the response carries non-empty `reasoning_content`.
- Real 3-turn session: turn 1 at xhigh consumed a 900-token cap in reasoning (expected for strength 512); turn 2 default low emitted a valid `write_file` tool call, `refactored.py` 2,778 bytes, checks pass; turn 3 resumed with `cache_n=1485` (60% prefix reuse), resumed TTFT 1.92 s, server decode 20.65 tok/s.

## Wave G6: production promotion and live verification (stock engine)

Profile: 256K `b1024 ub256`, q4_0 global KV, f16 SWA KV, CPU mmproj, default `reasoning_effort=low`, `ngram-mod n32`, port 8139, preloaded. Peak VRAM cap 12,150 MiB.

| Check | Result |
|---|---|
| Alias `glimmer-1.5` | HTTP 200, canonical `muse-glimmer-1.5`, content `ALIAS_OK`, finish `stop` |
| Default template | `Reasoning strength: 8` |
| Per-request `xhigh` | `Reasoning strength: 512`, `reasoning_content` 5,812 chars + final content, finish `stop` |
| Cold prefill / speed 3x256 | prose 22.97 tok/s median (ramp 20.6 -> 23.0 -> 27.2); code 55.79 median (ramp 19.8 -> 55.8 -> 143.1) |
| Extended 6x256 | prose 33.39 median (20.9 -> 27.3 -> 28.8 -> 38.0 -> 64.3 -> 100.8); code 156.11 median (steady state server 184.7-184.9); medians pulled down by 2 warm-up samples |
| Cold needle 120K | prompt 119,635 tokens, 265.54 s, 467.5 tok/s prefill, completion 120, finish `stop`, **3/3** codes in content |
| Peak VRAM | 12,018 MiB at cold needle, min free 269 MiB |
| Vision gate | PASS `(1) Red (2) Blue (3) 3060`, 10.965 s, peak 12,003 MiB |
| Tools | 4/4 PASS (nonstream, stream, tool role roundtrip, structured JSON) |
| Switch/rollback | no overlap between models; resident model returns to ready with VRAM 12,000 MiB, swap 0 |

## Wave P1: physics wall diagnosis and build sweep

Goal: explain the decode gap (21.29 tok/s vs 31.83 tok/s read-only ceiling) and prefill gap (579 vs 750-1,200 tok/s), and check every build flag and runtime option.

### Build sweep (`llama-bench -ngl 99 -fa on -t 6 -b 2048 -ub 512 -p 512,2048,4096 -n 128 -r 5`)

| Run | Flags / env | pp512 | pp2048 | pp4096 | tg128 | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| ctl (build 13499) | `-ot token_embd.weight=CPU` | 658.19 | 644.64 | 628.67 | 21.173 | 11,130 |
| P1-F16 | `GGML_CUDA_F16=ON` | 642.53 | 631.75 | 622.56 | 21.070 | 11,130 |
| P1-F16-MMQ | `GGML_CUDA_FORCE_MMQ=ON` | 641.87 | 632.77 | 622.87 | 21.061 | 11,130 |
| ctl no `-ot` | all-GPU | 640.44 | 632.44 | 622.53 | 21.040 | 11,130 |
| ctl graph OFF | `GGML_CUDA_DISABLE_GRAPHS=1` | 638.58 | 630.31 | 621.43 | 20.668 | 11,114 |
| ctl graph OPT | `GGML_CUDA_GRAPH_OPT=1` | 639.73 | 629.65 | 620.28 | 20.959 | 11,130 |

- No build or runtime flag beats control. Graphs OFF costs -2.4% decode; graph OPT is -1.0%.
- `GGML_CUDA_F16` does not exist in this tree; `GGML_CUDA_FORCE_MMQ=ON` is a no-op on `sm_86`; `-ot token_embd.weight=CPU` is a hardcoded no-op in `src/llama-model.cpp` (input embedding is always CPU).
- Clocks and power: pp4096 SM median 1,800 MHz, tg128 1,680 MHz, memory 7,301 MHz, power 169.6-169.8 W at the 170 W cap, 81-82 C. CUDA graphs are active (`CUDA graph warmup complete`, graph id reused 33 times).

### Top GPU kernels during tg128 (nsys, 129 token evals)

Total GPU kernel time 5.91 s, 45.8 ms/token vs 47.2 ms wall. Top 5 are 94.9% of GPU time:

| Kernel | Share | Calls/token | Effective weight BW |
|---|---:|---:|---:|
| `mul_mat_vec_q<IQ3_XXS, ncols=1, fused=1>` (FFN gate+up) | 49.1% | 52 | 235 GB/s |
| `mul_mat_vec_q<IQ3_XXS, fused=0>` (attn_gate + ffn_down) | 27.5% | 104 | 253 GB/s |
| `mul_mat_vec_q<IQ3_S>` (attn_output) | 6.3% | 52 | 211 GB/s |
| `mul_mat_vec_q<IQ2_S>` (attn_k + attn_q) | 6.1% | 104 | 174 GB/s |
| `mul_mat_vec_q<Q5_K>` (output head) | 5.9% | 1 | 341 GB/s (ceiling) |
| other (norms, attention, rope, quantize) | 5.1% | n/a | n/a |

The Q5_K head already runs at 341 GB/s, near the 335.8 GB/s read-only ceiling. IQ3_XXS matvecs are 76.6% of GPU time and achieve only 235-253 GB/s. Closing that gap would move decode from 21.2 toward about 29 tok/s.

### Interleaved server check at production flags

| Arm | Build | VRAM rest / peak | Prose greedy | `xhigh` | Code greedy | Exactness |
|---|---|---:|---:|---:|---:|---|
| P1-ctl1 | ctl 13499 | 11,996 / 12,014 | 41.347 | 22.336 | 202.733 | 5/5 |
| P1-cand | f16-mmq | 11,996 / 12,014 | 41.312 | 22.305 | 200.981 | 5/5 |
| P1-ctl2 | ctl 13499 | 11,996 / 12,014 | 41.317 | 22.308 | 200.736 | 5/5 |

5-prompt greedy exactness (`temp=0`, `seed=42`, `low`): all pairings 5/5 bit-identical. Accepted draft counters identical across builds.

## Wave P2: CUDA IQ3_XXS MMVQ kernel optimization (K1, K2, K3)

Goal: close the decode gap inside `mul_mat_vec_q`. Root cause in SASS: `vec_dot_iq3_xxs_q8_1` spent about 90% of loop instructions on sign unpacking and address math, not dp4a; grid and ksigns tables were read from global memory (`LDG.E.CONSTANT`). Baseline `IQ3_XXS fused=1` loop: 355 instructions per 16 dp4a, 63 registers (fused=1), 54 (fused=0).

| Kernel (`ncols=1`) | Baseline regs / smem / loop | K1 regs / smem / loop | K2 regs / smem / loop | K3 regs / smem / loop |
|---|---:|---:|---:|---:|
| `IQ3_XXS fused=1` | 63 / 768 B / 355 | 63 / 1,920 B / 272 | 40 / 768 B / 364 | 40 / 1,920 B / 283 |
| `IQ3_XXS fused=0` | 54 / 384 B / 187 | 50 / 1,536 B / 145 | 40 / 384 B / 187 | 40 / 1,536 B / 145 |
| `IQ3_S fused=0` | 56 / 384 B / 197 | 56 / 384 B / 197 | 40 / 384 B / 199 | 40 / 2,432 B / 153 |
| `IQ3_S fused=1` | 61 / 768 B / 387 | 61 / 768 B / 387 | 40 / 768 B / 405 | 40 / 2,816 B / 316 |
| `IQ2_S fused=0` | 48 / 384 B / 174 | 48 / 384 B / 174 | 40 / 384 B / 174 | 40 / 8,576 B / 133 |
| `IQ2_S fused=1` | 64 / 768 B / 328 | 64 / 768 B / 328 | 40 / 768 B / 339 | 40 / 8,960 B / 260 |
| `Q5_K fused=0` | 42 / 384 B / 99 | 42 / 384 B / 99 | 42 / 384 B / 99 | 42 / 384 B / 99 |

All kernels: 0 stack, 0 spill stores, 0 spill loads. K3 achieved 40 registers x 4 warps = 12 blocks/SM = 48 warps/SM (100% occupancy) for IQ3_XXS/IQ3_S and 44 warps/SM for IQ2_S (8 KB shared copy limits 12 to 11 blocks).

- K1: shared LUT (iq3xxs_grid 1,024 B + ksigns 128 B) once per CTA; exact nibble-to-byte mask formula replaces `unpack_ksigns` + `__vcmpne4` + `__vsub4`.
- K2: `__launch_bounds__(..., 11)` for IQ types at `ncols_dst=1` forces 40 registers with 0 spills (baseline was 63/56/48), raising occupancy 32/36/40 -> 48/48/44 warps.
- K3: K1 + K2 extended to IQ3_S and IQ2_S, with 2 KB and 8 KB shared grid copies.

### Live bench (`-ngl 99 -fa 1 -t 6 -p 512,2048,4096 -n 128 -r 5`)

| Run | Build | pp512 | pp2048 | pp4096 | tg128 | vs ctl mean |
|---|---|---:|---:|---:|---:|---:|
| ctl1 | stock 13499 | 651.361 | 638.300 | 626.455 | 21.192 | n/a |
| k1 | K1 shared LUT + sign cleanup | 642.305 | 633.909 | 624.133 | 22.716 | +7.70% |
| k2 | K2 launch bounds 11 | 640.977 | 632.498 | 620.965 | 21.263 | +0.82% |
| **k3** | **K3 combined** | 640.630 | 631.076 | 620.396 | **23.408** | **+10.99%** |
| ctl2 | stock 13499 | 640.565 | 630.071 | 620.411 | 20.990 | n/a |
| ctl nofusion | `GGML_CUDA_DISABLE_FUSION=1` | 613.987 | 606.114 | 597.358 | 20.132 | -4.55% |

### nsys of K3 (tg128, 129 token evals)

| Kernel call family | P1 time ms | K3 time ms | P1 GB/s | K3 GB/s | Delta |
|---|---:|---:|---:|---:|---|
| `mul_mat_vec_q<IQ3_XXS, fused=1>` | 2,900.60 | 2,497.61 | 235.33 | **273.30** | +16.3% |
| `mul_mat_vec_q<IQ3_XXS, fused=0>` | 1,627.45 | 1,550.08 | 252.73 | **265.34** | +5.0% |
| `mul_mat_vec_q<IQ3_S>` | 372.46 | 348.39 | 210.98 | **225.56** | +6.9% |
| `mul_mat_vec_q<IQ2_S>` | 357.57 | 428.83 | 174.07 | **145.14** | -16.6% regression |
| `mul_mat_vec_q<Q5_K>` | 350.19 | 350.25 | ~341 | ~341 | 0% |
| All GPU kernels | 5,908.79 ms | 5,490.61 ms | n/a | n/a | -7.1% |

The IQ2_S regression came from copying the 8 KB iq2s_grid per CTA, which is larger than the small attn_q/attn_k rows and cuts occupancy 48 to 44 warps.

### Server interleaved at 256K (`ctl1`, K3, `ctl2`)

| Arm | VRAM rest / peak | Prose greedy | `xhigh` | Code greedy | Exactness |
|---|---|---:|---:|---:|---|
| P2-ctl1 | 11,996 / 12,014 | 40.944 | 22.532 | 202.420 | 5/5 |
| P2-win K3 | 11,996 / 12,016 | 44.323 | 24.630 | 202.286 | 5/5 |
| P2-ctl2 | 11,996 / 12,014 | 40.954 | 22.505 | 202.648 | 5/5 |

K3 gains: prose +8.24%, xhigh +9.38%, code flat, prefill flat, 5/5 bit-identical. Next step: remove the IQ2_S shared copy (K3b).

## Wave P3: K3b fix and K4 instruction-count attempt

Goal: keep K3's IQ3_XXS/IQ3_S gain, fix the IQ2_S shared-copy regression, and test a 2-instruction sign negation / neg-grid select (K4).

### Grid audit and exactness proof

Actual grid bytes: `iq3xxs_grid` is `{4,12,20,28,36,44,52,62}` (min 4, max 62), `iq3s_grid` is `{1,3,5,7,9,11,13,15}`, `iq2s_grid` is `{8,25,43}`. Zero zero-bytes in all three tables. Because every byte is in `[1,255]`, `(v ^ 0xFF) + 1 == 256 - v` never carries across byte lanes, and `~g + 0x01010101` is exact per byte. Host test `tests/p3_sign_exactness.cpp` enumerates all 256 x 128 x 2 iq3xxs patterns, all 512 iq3s x 256, all 1,024 x 2 iq2s x 256, plus dp4a-layout dots: **720,896 sign checks + 65,536 dp4a-layout checks, 0 mismatches**, about 5 ms runtime. It also proves the K4 select `(g & ~m) | ((~g + 0x01010101) & m)`.

### ptxas stats

| Kernel (`ncols=1`) | K3 regs/smem/loop | K3b regs/smem/loop | K4 regs/smem/loop |
|---|---:|---:|---:|
| `IQ3_XXS fused=1` | 40 / 1,920 B / 283 | 40 / 1,920 B / 283 | 40 / 3,840 B / **188** |
| `IQ3_XXS fused=0` | 40 / 1,536 B / 145 | 40 / 1,536 B / 145 | 40 / 3,456 B / 98 |
| `IQ3_S fused=1` | 40 / 2,816 B / 316 | 40 / 2,816 B / 316 | 40 / 4,864 B / 264 |
| `IQ3_S fused=0` | 40 / 2,432 B / 153 | 40 / 2,432 B / 153 | 40 / 4,480 B / 126 |
| `IQ2_S fused=1` | 40 / 8,960 B / 260 | **40 / 768 B / 267** | 40 / 2,816 B / 214 |
| `IQ2_S fused=0` | 40 / 8,576 B / 133 | **40 / 384 B / 138** | 40 / 2,432 B / 112 |
| `Q5_K fused=0` | 42 / 384 B / 99 | 42 / 384 B / 99 | 42 / 384 B / 99 |

- K3b: K3 minus the 8 KB IQ2_S shared grid copy (reads global read-only path), keeping the magic sign expansion and 40-reg/48-warp launch bounds on IQ2_S. IQ3_XXS/IQ3_S code identical to K3.
- K4: K3b + shared sign-mask tables (`uint2` per entry), 2-instruction byte select (`~g + 0x01010100` + one `LOP3`), `LDS.64` on `{grid, neg-grid}` pairs. Loop hits 188 instructions (-33.6% vs K3, -48% vs baseline), 40 regs, 0 spills.

### Live bench

| Run | Build | pp512 | pp2048 | pp4096 | tg128 | vs ctl mean |
|---|---|---:|---:|---:|---:|---:|
| ctl1 | stock 13499 | 652.489 | 639.623 | 627.058 | 21.176 | n/a |
| k3 | K3 | 642.087 | 633.390 | 622.022 | 23.502 | +11.50% |
| **k3b** | **K3b** | 640.631 | 631.110 | 621.124 | **23.676** | **+12.33%** |
| k4 | K4 | 640.938 | 630.218 | 620.518 | **17.811** | **-15.50%** |
| ctl2 | stock 13499 | 639.916 | 629.713 | 620.201 | 20.979 | n/a |

K4 clock sampling (148 samples, 0.2 s): SM 1,792 MHz median, memory 7,301 MHz median, power 169.70 W median at the 170 W cap, 81 C, 100% utilization. Not clock-starved. K4 has 24 `LDS.64` per fused loop vs K3b's 16 `LDS` + 8 `LDS.U8` (about 192 B vs 72 B shared read per thread per loop, +167%), so it hit the `sm_86` shared-memory wall. Rejected.

### nsys of K3b (tg128)

| Kernel call family | K3 time ms | K3b time ms | P1 GB/s | K3 GB/s | K3b GB/s |
|---|---:|---:|---:|---:|---:|
| `mul_mat_vec_q<IQ3_XXS, fused=1>` | 2,497.61 | 2,497.11 | 235.3 | 273.3 | **273.3** |
| `mul_mat_vec_q<IQ3_XXS, fused=0>` | 1,550.08 | 1,550.01 | 252.7 | 265.3 | **265.4** |
| `mul_mat_vec_q<IQ3_S>` | 348.39 | 348.23 | 211.0 | 225.6 | **225.7** |
| `mul_mat_vec_q<IQ2_S>` | 428.83 | 363.46 | 174.1 | 145.1 | **171.2 (+18.0%)** |
| `mul_mat_vec_q<Q5_K>` | 350.25 | ~350 | ~341 | ~341 | ~341 |
| All GPU kernels | 5,490.61 ms | **5,424.72 ms** | n/a | n/a | -1.2% (42.56 -> 42.05 ms/token) |

### pp4096 kernel breakdown (K3b, `-p 4096 -n 0 -r 1`, total 13,089.9 ms)

| Kernel | Time ms | Share |
|---|---:|---:|
| `mul_mat_q<IQ3_XXS>` (3,264 calls) | 9,684.9 | 74.0% |
| `mul_mat_q<IQ2_S>` | 893.4 | 6.8% |
| `mul_mat_q<IQ3_S>` | 671.7 | 5.1% |
| `flash_attn_ext_f16` | 541.4 | 4.1% |
| `quantize_mmq_q8_1` | 381.2 | 2.9% |
| `unary_gated_op silu` | 298.4 | 2.3% |
| RMS norm | 342.3 | 2.7% |
| `sigmoid` | 61.9 | 0.5% |
| `rms_norm_mul_rope` | 51.3 | 0.4% |

Quantized matmuls together are 85.9% of prefill GPU time. Any prefill gain must come from `mul_mat_q`, not the decode kernels.

### Server interleaved at 256K (`ctl1`, K3b, `ctl2`)

| Arm | VRAM rest / peak | Prose greedy | `xhigh` | Code greedy | Prefill 4K/32K | Exactness |
|---|---|---:|---:|---:|---:|---|
| P3-ctl1 | 11,996 / 12,014 | 40.974 | 22.538 | 202.522 | 579.25 / 554.15 | 5/5 |
| **P3-win K3b** | 11,996 / **12,016** | **44.633** | **24.845** | 202.712 | 577.32 / 554.17 | **5/5** |
| P3-ctl2 | 11,996 / 12,014 | 40.887 | 22.465 | 201.370 | 579.63 / 553.40 | 5/5 |

K3b gains vs control mean: prose greedy **+9.04%** (44.633 vs 40.931), `xhigh` **+10.41%** (24.845 vs 22.502), code flat (+0.38%), acceptance counters identical, prefill flat within +/-0.4%. Exactness 5/5 in all pairings. K3b is the promoted build.

## Wave P4: prefill MMQ shared-LUT attempt and decode polish

Goal: attack `mul_mat_q<IQ3_XXS>` (74.0% of pp4096) and try moving `ksigns` out of decode shared memory. Base: K3b.

- M1: caches iq3xxs_grid (1,024 B) + ksigns (128 B) in dynamic shared memory after the x tile for the prefill `load_tiles_iq3_xxs` path, replaces sign unpacking with the shared table + magic nibble formula. `ptxas`: J=128 254 -> 240 registers, 0 spills; `load_tiles` SASS 772 -> 649 instructions (-15.9%); kb loop about 2,668 -> 2,545 (-4.6%).
- M2: M1 plus decode K3c, removes the 128 B ksigns copy from decode shared memory and reads it via global read-only path. IQ3_XXS `fused=1` loop 283 -> 298 instructions (+5.3%), shared loads 24 -> 16 (-33%), 40 registers, 0 spills, smem 1,920 -> 1,792 B. Arithmetic variant M2b had 309 instructions and was rejected offline.

### Interleaved bench

| Run | Build | pp512 | pp2048 | pp4096 | tg128 | vs K3b mean |
|---|---|---:|---:|---:|---:|---:|
| ctl1 | stock 13499 | 651.128 | 638.366 | 625.854 | 21.135 | stock is +11.85% tg behind K3b |
| k3b1 | K3b | 640.774 | 632.484 | 621.256 | 23.660 | n/a |
| m1 | **M1** | 639.628 | 629.960 | **620.444** | 23.641 | pp -0.06%, tg +0.01% |
| m2 | **M2** | 638.378 | 629.401 | **619.883** | 23.698 | pp -0.15%, tg +0.25% |
| k3b2 | K3b | 639.123 | 629.747 | 620.337 | 23.618 | n/a |
| K3b mean | n/a | n/a | n/a | 620.796 | 23.639 | n/a |

### pp4096 nsys breakdown (K3b vs M1)

| Kernel family | K3b ms (share) | M1 ms (share) | M1 vs K3b |
|---|---:|---:|---:|
| `mul_mat_q<IQ3_XXS>` (3,264 calls) | 9,513.283 (73.87%) | 9,634.257 (74.17%) | **+1.27% slower** |
| `mul_mat_q<IQ2_S>` | 877.697 (6.82%) | 873.802 (6.73%) | -0.44% |
| `mul_mat_q<IQ3_S>` | 659.856 (5.12%) | 656.970 (5.06%) | -0.44% |
| `mul_mat_q<Q5_K>` | 57.694 (0.45%) | 57.487 (0.44%) | -0.36% |
| All GPU kernels | 12,878.660 | 12,989.646 | +0.86% |

M1 cut SASS by 15.9% and registers 254 -> 240, yet the dominant prefill kernel got 1.27% slower. The added shared LUT (32 `LDS` grid + 16 `LDS.U8` per thread per kb) contends with the MMA path's shared tile loads x/y traffic. MMQ prefill is shared-memory-bandwidth/latency bound, not instruction-issue bound. M2's decode change was inside noise (+0.25%). Both rejected; this is the third consecutive lever inside noise or rejected at the `sm_86` wall, so K3b is the decode and prefill plateau.

## Wave P5: K3b live promotion and verification

K3b (`patches/k3b-sm86-iq3xxs.patch`) promoted to the 256K production profile, default `reasoning_effort=low`, port 8139, CPU mmproj, ngram-mod n32. Verified live through the gateway.

| Check | Result |
|---|---|
| Engine `--version` | `1.2.0-dev (build 13499, commit 116c31133)`, exit 0 |
| Alias `glimmer-1.5` | HTTP 200, canonical `muse-glimmer-1.5`, content `ALIAS_OK`, finish `stop` |
| `xhigh` override | HTTP 200, `reasoning_content` 4,083 chars + content 92 chars (`17 times 23 ... gives 391`), finish `stop`, 42.744 s |
| Prose greedy 6x256 | median wall 34.894 tok/s (server 35.419; ngram-mod ramp 23.1 -> 191.2) |
| Prose `xhigh` 6x256 | median wall **24.521** tok/s (server 24.757; range 22.624-26.786) = **+8.97%** vs P3 control mean 22.502 (P3 K3b was 24.845, +10.41%; within run noise) |
| Code greedy 6x256 | median wall **162.200** tok/s (server 178.130; steady 161.7-163.7 wall / 177-179 server) |
| Tools (strict, 4 checks) | **4/4 PASS**: nonstream tool call, stream tool call, tool role roundtrip, structured JSON |
| Vision gate | **PASS** `(1) Red (2) Blue (3) 3060`, 11.916 s, 29 samples, min free VRAM 271 MiB (peak about 12,017 MiB) |
| Resource envelope | monitor max VRAM **12,016 MiB** (cap 12,100 target / 12,150 hard), min free 271 MiB, min available host memory 9,353,932 kB (about 8.92 GiB), swap 0 kB at every sample, no OOM or errors |
| Final state | one resident model `muse-glimmer-1.5:ready`, `nvidia-smi` 12,016 MiB used / 271 free, swap 0, 0 leftover test processes |

## Final plateau summary

- K3b (`patches/k3b-sm86-iq3xxs.patch`) is the promoted build: 40 registers, 0 spills, 48 warps/SM, 273.3 GB/s on dominant IQ3_XXS MMVQ (about 83.5% of the 327.3 GB/s D2D ceiling), 5/5 bit-identical.
- Prefill stays at 554-579 tok/s on the 256K profile (and 599/572 at 131K with `b2048/ub512`); M1/M2 proved MMQ prefill is shared-memory bound.
- Quality stays at 17/18 with `low` default (7/8 battery, 6/6 coding, 4/4 tools), 8/8 battery at `medium`, vision PASS in 10.3-11.9 s, 120K cold needle 3/3.
- Negative results kept: IQ2_M + INT4-Q4_K (fast but 10-11/18 quality and 8 MiB margin), DFlash Q2_0 (1.1% acceptance), DFlash Q3_K_S `-ngld 4` (16.5 tok/s), K4 (188-instruction SASS but +167% shared read, 17.811 tok/s), M1/M2 (flat prefill, shared-memory bound).
