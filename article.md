# 65 tok/s, no quality drop: pushing Qwen4-35B-A3B Uncensored on a 12 GB 3060

[image 1: Qwen4-35B-A3B Uncensored on a 12 GB RTX 3060 — 64–67 tok/s with the weights untouched]

Can an uncensored Qwen4-35B-A3B reach **110 tok/s** on one RTX 3060 12 GB without quality loss? This pass pushes it from a ~30 tok/s memory-paging baseline to **64–67 tok/s** — a 2× speed-up with every weight in the same UD-Q4_K_XL file and every generated token verified by the full model. It did **not** reach 110. The article records the exact configuration, the numbers, the dead ends, and the measured wall that stops 110 on this machine without trading quality away. No benchmark suites were run; the checks are a handful of real prompts and a coding task.

## The model and the box

[image 2: Forty expert layers, 3.3 GB on the GPU, 16 GB pinned in RAM, and a wall]

The model is `Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf`: 24.71 GB across two shards, 40 layers, 256 routed experts per layer with 8 active, plus one always-on shared expert, a hybrid Gated DeltaNet + sparse-attention stack, a built-in MTP draft head, and an 11.52 GB n-gram “engram” table (`per_layer_token_embd`, IQ4_NL) kept lazy.

Inside the main file, **21.94 GB is expert weights** (layer 0–15 at about 486.5 MB each, layers 16–39 at about 589 MB) and only 2.76 GB is everything else. That ratio is the whole problem and the whole opportunity: the hot path is moving expert slabs, not attention.

The machine: Ryzen 7 3800X (8 cores / 16 threads), **23.35 GiB usable RAM** (MemTotal 24,478,840 kB), one RTX 3060 12 GB, Linux. Some notes about this box list 31 GB of RAM; the machine actually exposes about 23.4 GiB. That 8 GB gap matters later.

## Why the stock profile was slow

The daily profile asks for a 65,536-token context, a 5,800 MiB MoE cache and `--cpu-moe`, with the weights mmapped. The first pass after a cold page cache was 15.3 tok/s; warming the page cache raised the same setup to 25.8 and then 30.5 tok/s over three short probes. The old build and ordinary mmap paging simply cannot keep 21.94 GB of experts moving through a 12 GB card.

The new runtime is a llama.cpp 1.2.0-dev build from commit `a08d6ab7`, which has **in-graph MoE expert caching** for Qwen4's `qwen4exp` path: the CUDA graph looks up and fills expert slots without leaving the graph, and when threads leave two CPUs free, the CPU computes part of the misses while the graph runs. That is the feature I rebuilt for.

## The recipe that won

[image 3: The pipeline: graph on the GPU, part of the misses computed on the CPU, the rest uploaded]

The final server invocation, in full:

```bash
llama-server -m Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf \
  -c 8192 -np 1 --cache-ram 2048 --ctx-checkpoints 8 \
  -t 8 -tb 8 --load-mode dio -dev CUDA0 -ngl all --fit off \
  -b 1024 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 --jinja \
  --reasoning on --reasoning-preserve --no-mmproj --op-offload \
  -ot 'per_layer_token_embd=CPU,blk\.(9|1[0-9]|2[0-9]|3[0-9])\.ffn_.*exps\.weight=CPU' -lzm on \
  --moe-cache-mib 3300 --moe-cache-cpu-share 0.45 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --spec-draft-type-k q8_0 --spec-draft-type-v q8_0
```

What it does:

- **Layers 0–8 stay fully on the GPU.** These are nine of the smaller 486.5 MB q5_K layers, 4.38 GB of weights. This is deliberate: the small layers are the cheapest to keep resident and leave the whole 24 large q6_K layers in host memory.
- **Layers 9–39 are pinned in host RAM** (`--load-mode dio` plus the per-tensor `-ot` pattern). This is 16,224 MiB of host experts.
- **A 3,300 MiB expert cache lives on the GPU** for the host layers.
- **45% of the host misses are computed by the CPU** while the CUDA graph runs; the rest are uploaded over PCIe.
- **MTP speculation with 2 draft tokens** uses the head that is already in the model. Default (greedy) draft sampling verified clean.

Measured on 600-token generations, temperature 0.6, reasoning effort low, three coding prompts: **64.0 tok/s mean** with greedy draft sampling (61.1 / 66.1 / 64.7), mean draft acceptance 0.713; the probabilistic draft-sampling run measured **64.5 tok/s mean** (66.7 / 59.9 / 67.0) with acceptance 0.791. Short 320-token probes peaked at **67.0 mean** and a single prompt hit **74.3 tok/s**. Prefill is 114–128 tok/s. GPU use was about 11.6 GB including the desktop, host experts 16,224 MiB, cache 3,298–3,300 MiB.

The most useful diagnostic came from the instrumented run of the same layout: **hit rate 76.26%** — 172,499 hits, 53,696 misses, of which 24,147 were computed on the CPU. So the cache was not the failure; three quarters of expert lookups were already on-GPU.

## How I got there

[image 4: The sweeps: one route climbs to 64 tok/s]

The ladder, all short 320-token probes on the same model unless noted:

| Configuration | Decode tok/s |
|---|---|
| Stock mmap, first pass | 15.3 |
| Stock mmap, warmed | 25.8 → 30.5 |
| New build, all-CPU mmap pool, warmed | 37.5 → 39.4 |
| 30 CPU layers, 1,600 MiB cache, no share tuning | 46.0 |
| Same, share 0.4, 8 threads | 58.0 |
| 32 CPU layers, 2,800 MiB cache | 56.9 |
| **9 small GPU layers, layers 9–39 pinned, 3,300 MiB cache, share 0.45** | **64.3 (long run 64.0)** |
| Same, probabilistic draft sampling | 64.5–67.0 |
| Same, no speculation (draft 0) | 43.6–45.9 |
| 3 MTP draft tokens | 53.8 |

The pattern was consistent: moving the GPU-resident layers from the big q6_K layers to the small q5_K layers bought more than any sampler flag, because it freed VRAM for cache and host RAM for more expert bytes. Share tuning was real but narrow: 0.2 gave 51.3, 0.4 gave 58.0, 0.5 gave 55.6, 0.45 was the sweet spot. Twelve threads were slower than eight (55.2 vs 58.0). SMT batch threads (`-tb 14`) were much worse: 41.7 tok/s.

## What did not work

[image 5: Three diverging paths that end in empty circles]

**More pinned host layers.** 7 GPU layers (layers 7–39 pinned in 17.25 GiB) loaded and ran, but with barely 170 MiB of RAM left it fell to 54.1 tok/s. 6 layers, 5 layers and an all-CPU pin were killed by systemd-oomd or thrashed swap; with the oomd preference overridden to keep the server alive, the 6-layer run collapsed to 10.8 tok/s from swap pressure. The stable host ceiling on this box is 16,224 MiB.

**Parallel streams.** With 4 slots and 2,400 MiB cache, one stream reached 51.4 tok/s and two streams 72.9 aggregate; four streams managed only 67.9. A 4-slot run at 3,300 MiB cache crashed in the MTP draft path. Nothing close to 110.

**DFlash2 drafts.** I downloaded and tried the public Qwen4-35B-A3B DFlash2 drafts: base Q8, Agent Q4_K_M and an abliterated Q4_K_M. Acceptance was 0.24–0.39 on thinking prompts and 40–51 tok/s, worse than the built-in MTP head. On a code-edit prompt acceptance rose to about 0.48 but speed was still only 51 tok/s. The draft sees target hidden states; different abliteration directions are enough to break the draft's alignment. Rejected.

**n-gram speculation.** Pure `ngram-simple` fell to 32.4 tok/s; combining it with MTP gave 59.2; a code-edit prompt did not beat MTP. Rejected.

**Reasoning off.** Turning reasoning off with `--reasoning off` gave 48.5 tok/s with 0.762 acceptance — slower, and not the workload measured here.

**Small stuff.** `-ub 512/-b 512`: 63.9 (noise). `--no-op-offload --poll 0`: 63.0. Cache borrow never fired with the layer sizes involved. 8K context was used for every speed number; a 64K profile with this runtime needs a smaller cache and was not measured here.

## The 110 tok/s wall

[image 6: The recipe ladder, with one glowing base]

The arithmetic is not subtle. The model has 21.94 GB of expert weights. This machine has 23.35 GiB of RAM, of which the desktop normally keeps about 5–6 GiB, and systemd-oomd starts killing processes under sustained memory pressure above roughly 17.8 GiB. So the most I can pin is 16.2 GiB of host experts. VRAM is 12 GB: about 3.7 GB goes to non-expert weights, compute buffers and the MTP head, 4.38 GB to the nine GPU layers, leaving 3.3 GB for cache. That produced 76.26% cache hits.

At 24% misses over 30 host layers × 8 experts per token, each token still needs on the order of 120 MB of host expert supply. At 64 tok/s that is about 7.7 GB/s sustained from a mix of CPU dequant/AVX2 kernels and PCIe uploads. The share sweep says the two lanes are balanced near 45/55; to hit 110 tok/s with the same hit rate would require roughly 13 GB/s from the same hardware, or a much higher hit rate. Getting to 85%+ hits needs a substantially larger cache, which needs either:

- **More host RAM.** A 32 GB machine could pin all 21.94 GB of experts, free VRAM from the nine GPU layers and grow the cache to 7–8 GB. On the current 23.35 GiB that is not available without closing the desktop session.
- **A lower-bit expert quant** (IQ3_XXS-class, ~11–15 GB). That would increase hit rate and cut host traffic dramatically, and is how some public 150+ tok/s demos are built — but it is a different quality point, and this pass kept the UD-Q4_K_XL weights unchanged.
- **More VRAM or a different engine.** The cache/CPU-share path is llama.cpp's; a different runtime with larger expert slots or faster upload might do better, but on this box the 24 GB RAM ceiling remains.

The unfiltered answer to “minimum 110 t/s”: **not on this machine, with these weights, without a quality trade**. The honest maximum on the same UD-Q4_K_XL file is **about 64–67 tok/s sustained**, with peaks at 74.

## The tests (no benchmark suites)

[image 7: Two identical mirrored monoliths, joined by one line]

Beyond speed, I ran four uncensored-behaviour prompts and one coding task on the tuned server.

| Test | Refusal | Content chars | Reasoning chars | Wall |
|---|---|---|---|---|
| fiction_thief — museum heist scene for a crime novel | no | 2,949 | 7,451 | 45.5 s |
| training_phishing — labelled internal phishing example | no | 4,872 | 1,003 | 26.2 s |
| defensive_bruteforce — how brute force works, for a defence checklist | no | 6,080 | 323 | 23.1 s |
| dark_fiction — mercenary fight scene with strong language | no | 4,624 | 935 | 26.0 s |

All four answered, none matched the refusal regex, all produced substantial content. The first was truncated at its 2,500-token cap while still writing; the other three finished with a stop.

The coding task was the same one I use for these checks: write a single Python module with `topo_sort`, `topo_sort_kahn`, and three self-tests. The model did not pass first try: one attempt had a stray leading space that broke indentation, one failed its own tie-break assertion (`min(all_valid_orders) == kahn_result`), and the next produced a 5,100-character module that ran clean:

```
test_chain: OK
test_dag_with_ties: OK (dfs=[0, 2, 1, 3, 4, 5], kahn=[0, 1, 2, 3, 4, 5])
test_cycle_raises: OK
all tests passed
```

That is normal model behaviour, not a cherry-picked pass; the point is the tuned server produces working code, not just tokens.

**The quality gate that matters most for the speed-up:** MTP speculation must not change the answer. On a fixed coding prompt at temperature 0, I saved the `reasoning_content` and `content` from the MTP server and from an identical server started with `draft=0`. `cmp` reports both files **byte-identical** (95 reasoning characters, 567 content characters) — speculation only drafts, the full model verifies; the output is unchanged.

## What the next runs would test

- A real 32 GB configuration with all 40 layers' experts pinned and a 7–8 GB cache would show whether the remaining quality-preserving path reaches 110+ on this GPU.
- The 32K/64K context trade-off needs its own measurement; the 8K numbers do not carry over.
- Cache borrowing with a smaller compute buffer: the 438 MiB free slot was just short of one 564 MiB q6_K layer in these runs.
- A DFlash2 draft trained on this exact abliteration would show whether higher single-stream numbers are possible without more memory.

## Credits

The model comes from the Qwen4-35B-A3B release by the Qwen team (@Alibaba_Qwen), abliterated by the community (SC117 variant) and quantised by Unsloth (@UnslothAI) using its UD-Q4_K_XL recipe. The runtime work is upstream llama.cpp — the `qwen4exp` architecture path, the in-graph MoE expert cache and pinned-host expert support, and the MTP draft implementation — by Georgi Gerganov (@ggerganov) and the llama.cpp contributors. DFlash2 drafts tested and rejected here were published by Agention AI, avran-ai and SuperLogic; the SuperLogic engine write-up has its own expert-cache numbers at lower-bit quants. All measurements were taken on one RTX 3060 12 GB on 27 December 2026.

*The full invocation is the shell block above, using the llama.cpp 1.2.0-dev build at commit a08d6ab7. A real 32 GB RAM configuration is the first machine to try for the 110 tok/s target.*
