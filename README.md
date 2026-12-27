# Qwen4-35B-A3B Uncensored on one RTX 3060 12 GB — full inference recipe

Measured Dec 2026 by [@1101hati](https://x.com/1101hati). Article:
[65 tok/s, no quality drop: pushing Qwen4-35B-A3B Uncensored on a 12 GB 3060](https://x.com/1101hati/article/2137256577585332640).

A 35B-parameter MoE model with **21.94 GB of expert weights** does not fit in 12 GB of VRAM or
23 GB of RAM. This recipe gets **64–67 tok/s decode** on one RTX 3060 while keeping the original
UD-Q4_K_XL weights untouched: 9 small expert layers stay on the GPU, 31 host layers (16,224 MiB)
are pinned in RAM with `--load-mode dio`, a 3,300 MiB expert cache lives in VRAM, the CPU computes
45% of cache misses while the CUDA graph runs, and the built-in MTP head drafts 2 tokens.

The study target was 110 tok/s. It was **not reached** with these weights on this machine; the
last section shows the measured memory/bandwidth wall and the two routes that could cross it
(32 GB of RAM, or a lower-bit quant — which would be a different quality point).

## TL;DR

| Item | Value |
|---|---|
| Model | `Qwen4-35B-A3B-abliterated-UD-Q4_K_XL` (SC117 abliteration, Unsloth UD-Q4_K_XL) |
| Main file | 24.71 GB across two GGUF shards + 11.52 GB lazy engram table (`per_layer_token_embd`) |
| Architecture | `qwen4exp`, 40 layers, 256 routed experts, 8 active + 1 shared, hybrid Gated DeltaNet + sparse attention, built-in MTP head |
| GPU | RTX 3060 12 GB (360 GB/s theoretical), CUDA arch 86 |
| CPU / RAM | Ryzen 7 3800X 8C/16T, **23.35 GiB usable RAM** (this box exposes 24,478,840 kB) |
| Runtime | llama.cpp 1.2.0-dev, commit `a08d6ab7`, in-graph MoE expert cache + pinned-host experts |
| Best decode | **64–67 tok/s** at 8K context: 64.0 long-run greedy mean (61.1 / 66.1 / 64.7), 64.5 probabilistic, single prompt peak 74.3 |
| Best decode, 32K context | **55–56 tok/s** short-prompt mean (3,000 MiB cache, share 0.40–0.45); 51.6–56.6 tok/s decode on a 28.9K-token prompt; prefill 796–878 tok/s |
| Draft acceptance | 0.71–0.79 mean (MTP, 2 draft tokens) |
| Cache | 3,298.3 MiB for 16,224 MiB host experts, 45% CPU share, **76.26% hit rate** |
| Quality | same weights; greedy output with MTP vs no speculation **byte-identical** |
| 110 tok/s | not reached — needs ~13 GB/s host-expert supply vs ~7.7 GB/s measured, or a larger cache |

## Hardware and model

- GPU: NVIDIA RTX 3060 12 GB, CUDA arch 86. VRAM use in the final recipe is ~11.6 GB including
  the desktop session.
- CPU: Ryzen 7 3800X, 8 physical cores / 16 threads. `-t 8 -tb 8` uses the 8 physical cores and
  leaves SMT siblings free; `-tb 14` was slower.
- RAM: the machine exposes **23.35 GiB usable** (MemTotal 24,478,840 kB). At most **16,224 MiB**
  of host experts could be pinned before systemd-oomd or swap pressure destroyed throughput. A
  32 GB board is the first configuration that would allow pinning all 21.94 GB of experts.
- Model: [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF),
  file `Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf` (the second shard must sit beside it).
  The main file is 24.71 GB: **21.94 GB expert weights** (layers 0–15 about 486.5 MB each,
  layers 16–39 about 589 MB each) and only 2.76 GB everything else. The 11.52 GB engram table is
  kept on CPU and lazy (`-lzm on`).

## Build llama.cpp

The recipe needs the in-graph MoE expert cache and pinned-host paths present in the tested build:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout a08d6ab7   # llama.cpp 1.2.0-dev, Dec 2026
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON
cmake --build build-cuda -j "$(nproc)"
```

Verify that the binary accepts the `--moe-cache-mib`, `--moe-cache-cpu-share`, `-ot`, and
`--spec-type draft-mtp` options before running the recipe. Newer upstream commits may rename
flags; pin the commit if you want the measured behaviour.

## The exact recipe

Save this as `scripts/run-server.sh` or run the command directly. Set `MODEL` and `BIN` to your
paths; the second GGUF shard is read automatically from the first shard's name.

```bash
MODEL="$HOME/.cache/llama-models/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf"
BIN="$HOME/llama.cpp/build-cuda/bin/llama-server"

"$BIN" -m "$MODEL" \
  -c 8192 -np 1 --cache-ram 2048 --ctx-checkpoints 8 \
  -t 8 -tb 8 --load-mode dio -dev CUDA0 -ngl all --fit off \
  -b 1024 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 --jinja \
  --reasoning on --reasoning-preserve --no-mmproj --op-offload \
  -ot 'per_layer_token_embd=CPU,blk\.(9|1[0-9]|2[0-9]|3[0-9])\.ffn_.*exps\.weight=CPU' -lzm on \
  --moe-cache-mib 3300 --moe-cache-cpu-share 0.45 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 \
  --host 127.0.0.1 --port 8091 --log-verbosity 3
```

What each part does:

- **GPU layers 0–8.** Those are nine small 486.5 MB q5_K layers (4.38 GB): the cheapest layers to
  keep resident, leaving all 24 large q6_K layers in host memory. All other layers are offloaded
  with `-ngl all` and then moved back to CPU by the `-ot` expert pattern for layers 9–39.
- **Host experts pinned.** `--load-mode dio` allocates layers 9–39 in pinned host memory (16,224 MiB);
  `-ot` selects exactly the expert tensors of those layers (not attention or shared experts).
- **Expert cache.** `--moe-cache-mib 3300` puts a 3,300 MiB LRU expert cache on CUDA0 for the host
  layers. The per-layer expert group size (564.2 MiB for a q6_K layer) is larger than the free
  compute buffer in this configuration (see batch-size sweep), so the cache did not borrow extra
  VRAM from the compute buffer.
- **CPU share.** `--moe-cache-cpu-share 0.45` lets the CPU compute 45% of the cache misses while
  the CUDA graph runs; the remaining 55% arrive by PCIe upload. Eight threads leave two logical
  CPUs free, which is what enables the in-graph CPU path.
- **MTP speculation.** `--spec-type draft-mtp --spec-draft-n-max 2` uses the MTP head in the model
  itself; no draft model is loaded. Keep default greedy draft sampling for exact greedy parity.
  Probabilistic draft sampling was faster in one short probe (67.0 vs 64.3 mean) but the long-run
  difference was noise (64.5 vs 64.0), so the safe default is used here.
- **Context.** 8,192 tokens with q8_0 KV cache is the default recipe; the 32K follow-up measured
  `-c 32768` with `--moe-cache-mib 3000` (other flags unchanged) at 55–56 tok/s. 64K still needs a
  smaller cache and was not measured.
- **Engram table.** `per_layer_token_embd=CPU` and `-lzm on` keep the 11.52 GB n-gram table lazy on
  the CPU instead of loading it into VRAM or pinned RAM.

## Results

All speed probes: three coding prompts, temperature 0.6, `top_p 0.95`, `top_k 20`, reasoning
effort low, 600 generated tokens for the long run, no prompt cache (`cache_prompt: false`).
Decode is `predicted_per_second` from `llama-server` timings.

| Configuration | Decode tok/s |
|---|---|
| Stock mmap profile, first pass after cold page cache | 15.3 |
| Stock mmap profile, warmed | 25.8 → 30.5 |
| All-CPU mmap pool, warmed (cache 5.8–7.2 GB) | 37.5 → 39.4 |
| 30 CPU layers, 1,600 MiB cache, no share tuning | 46.0 |
| Same, CPU share 0.4, 8 threads | 58.0 |
| 32 CPU layers, 2,800 MiB cache | 56.9 |
| **9 small GPU layers, layers 9–39 pinned, 3,300 MiB cache, share 0.45** | **64.3** |
| Final long run, greedy MTP 2 | **64.0** mean (61.1 / 66.1 / 64.7) |
| Final long run, probabilistic draft sampling | **64.5** mean (66.7 / 59.9 / 67.0) |
| Short probes, probabilistic | **67.0** mean, one prompt **74.3** |
| Same layout, no speculation (`draft 0`) | 43.6–45.9 |
| Same layout, MTP 3 draft tokens | 53.8 |

Instrumented run of the identical layout (`--log-verbosity 4`):

- `CUDA0 MoE cache size = 3298.30 MiB for 16224.00 MiB of host experts, 45% of the misses on the CPU`
- `hits = 172499, misses = 53696 (24147 on the CPU), hit rate = 76.26%`
- prefill 114–128 tok/s on the probe prompts; GPU use ~11,623 MiB including the desktop.

Shared-expert and attention weights stay on the GPU; only routed expert tensors are offloaded.
That is why the hit rate is 76% even though only 3.3 GB of cache is present: the cache stores
whole expert slabs and services the routed-expert lookups for all 31 host layers.

## Tuning ladder

1. **Start from stock mmap.** 15.3 cold / 30.5 warm tok/s. Not enough page cache to hold 21.94 GB
   of experts plus everything else.
2. **Enable the new in-graph cache path with all experts on CPU.** 37.5–39.4 tok/s warm. The cache
   works, but every miss is either a CPU compute or a PCIe upload from pageable/mmapped memory.
3. **Pin host experts with `--load-mode dio` and move 30 layers to CPU.** 46.0 → 58.0 tok/s after
   setting CPU share 0.4 and 8 threads. Share sweep: 0.2 → 51.3, 0.4 → 58.0, 0.5 → 55.6, 0.45 →
   the final 64+ with the better placement.
4. **Move the GPU-resident layers from the big q6_K layers to the small q5_K layers.** Nine small
   layers (4.38 GB) instead of larger layers freed VRAM for a 3,300 MiB cache and put more bytes
   in host RAM: **64.3 tok/s**.
5. **Add MTP draft 2.** No-speculation is 43.6–45.9; MTP 2 lifts the layout to 64.0 mean with
   0.71–0.79 acceptance. MTP 3 drops to 53.8 (worse acceptance, more wasted verification).
6. **Stop at the memory ceiling.** Seven GPU layers / 17.25 GiB pinned fell to 54.1 tok/s with
   under 200 MiB RAM left; 6 or fewer GPU layers were killed by systemd-oomd or collapsed into
   swap thrash (10.8 tok/s).

## Batch-size and ubatch sweep

Batch size changes the compute buffer, so I swept `-b/-ub` on the final `ot9` layout to see whether
the cache could borrow enough VRAM for one more 564.2 MiB expert layer:

| `-b/-ub` | Decode tok/s | Free compute buffer during generation | Borrow fires? |
|---|---:|---:|---|
| 64 | 60.5 | 362.65 MiB | no — needs 564.20 MiB |
| 256 | 49.7 | 376.40 MiB | no |
| 512 | 63.9 | 394.73 MiB | no |
| 1024 (final baseline) | 64.0–64.5 | not logged | no |
| 2048 | 46.2 | 504.73 MiB | no — still 59.5 MiB short |

Even at `-ub 2048` the compute buffer left only 504.7 MiB free, while decode dropped to 46 tok/s
and GPU use rose to 11,733 MiB. Smaller ubatches hurt prefill/CPU-share throughput (down to 49.7
at 256). The cache stayed at 3,298.3 MiB for every batch size and the 76.26% hit rate was
unchanged, so batch sizing does not shift the memory wall.

## 32K context follow-up

The 8K recipe is not the only context size that fits. Raising `-c` to 32768 with q8_0 KV adds only
about 382 MiB of VRAM over the 8K build (the hybrid sparse-attention KV is small), so the expert
cache has to give up roughly 300 MiB: **`--moe-cache-mib 3000`** keeps the same 12 GB card within
its limit (11,707 MiB used including desktop; ~580 MiB headroom). Host layout, threads, MTP and
CPU-share flags are unchanged.

| 32K configuration | Decode tok/s (3 × 600-token probes) | Draft acc | Cache hit rate |
|---|---:|---:|---:|
| cache 2,800 MiB, share 0.45 | 54.8 (56.0 / 55.7 / 52.7) | 0.739 | — |
| cache 3,000 MiB, share 0.45 | 55.0 (45.5 / 61.7 / 57.7) | 0.738 | 73.05% |
| cache 3,000 MiB, share 0.50 | 53.8 (55.9 / 45.2 / 60.3) | 0.683 | — |
| cache 3,000 MiB, share 0.40 | **56.0** (61.4 / 55.5 / 51.2) | 0.778 | 71.92% |

Per-run speed varies with MTP acceptance (0.68–0.78 mean), as at 8K. The 32K result is **~55–56
tok/s**, about 13% below the 8K 64.0 tok/s, and the hit rate falls from 76.26% to 71.9–73.1%
because the cache is 300 MiB smaller. Share 0.40–0.45 is the useful band; 0.50 was slower.

**Long-context retrieval test (28,910 prompt tokens):** a synthetic engineering handoff with three
facts planted at ~20%, ~50% and ~80% of the document was sent with temperature 0 and a 800-token
cap.

- prompt tokens 28,910; wall 34.5 s at share 0.45 (prefill **877.8 tok/s**), decode **56.6 tok/s**,
  draft acceptance 0.919; answer returned all three facts exactly (`ORBIT-7731`,
  `Thursday 03:40 UTC`, `Mira Kowalski`).
- share 0.40 repeat: 38.05 s wall, prefill **795.8 tok/s**, decode **51.6 tok/s**, acceptance 0.919,
  all three facts exact.
- a 15,380-token version also passed 3/3 (prefill 765.6 tok/s, decode 56.9 tok/s).

The `ubatch > 8` prefill path is the weak spot in the cache: the shutdown log showed **18.85%**
hits for ubatches above 8 (3.5K lookups, 1.69 GB uploaded) versus 71.9–73.1% for decode ubatches.
That is why long prompt prefill runs at ~800–880 tok/s while decode stays above 50. A 29K-token
agent prompt costs roughly 33–38 s of prefill and then decodes at ~52–57 tok/s on this box.

For a 32K daily-driver config use `-c 32768 --moe-cache-mib 3000 --moe-cache-cpu-share 0.45`; the
measured alternative 0.40 is within noise and slightly better on the short probes. 64K context
was not measured; it will need a smaller cache again.

## What did not work

| Attempt | Result | Why |
|---|---:|---|
| DFlash2 draft, base Q8 | 40.4 tok/s, acc 0.252 | draft hidden-state/abliteration mismatch |
| DFlash2 draft, Agent Q4_K_M, n=4 | 50.9 tok/s, acc 0.386 | still below built-in MTP |
| DFlash2 draft, abliterated Q4_K_M, n=7 | 42.9 tok/s, acc 0.244 | acceptance 0.24 on thinking prompts; 0.48 on code edit / 51 tok/s |
| Pure `ngram-simple` speculation | 32.4 tok/s | no useful overlap on fresh generation |
| MTP + `ngram-simple` combined | 59.2 tok/s | no gain over MTP alone |
| Reasoning off (`--reasoning off`) | 48.5 tok/s, acc 0.762 | slower, and not the target workload |
| `-ub 512 -b 512` | 63.9 tok/s | noise vs 64.3 |
| `--no-op-offload --poll 0` | 63.0 tok/s | no gain |
| `-tb 14` (SMT batch threads) | 41.7 tok/s | SMT contention |
| 2 parallel streams / 4 slots | 72.9 tok/s aggregate (2), 67.9 (4, cache 2,400 MiB); 4-slot at 3,300 MiB crashed in MTP draft | per-stream latency drops, aggregate stays under target |
| 7 GPU layers, 17.25 GiB pinned | 54.1 tok/s | RAM margin under 200 MiB |
| 6 GPU layers / all-CPU pin | killed by systemd-oomd; 10.8 tok/s with oomd omitted | swap thrash at 23.35 GiB RAM |

DFlash2 drafts were tested from three public Qwen4-35B-A3B DFlash2 GGUF repos (base, Agent and
abliterated). The draft consumes target hidden states; a different abliteration direction is
enough to make its proposals miss, so the model's own MTP head was both faster and simpler.

## Why 110 tok/s is a wall on this machine

The model has **21.94 GB of expert weights**. This machine has 23.35 GiB of RAM; the desktop holds
about 5–6 GiB; systemd-oomd starts killing processes under sustained pressure above roughly
17.8 GiB. The maximum stable pinned host expert set was 16,224 MiB. VRAM is 12 GB: about 3.7 GB
goes to non-expert weights, compute buffers and the MTP head, 4.38 GB to the nine GPU layers,
leaving 3,300 MiB for the expert cache. That produced 76.26% cache hits.

At ~24% misses over 30 host layers × 8 experts per token, each token still needs on the order of
**120 MB** of host expert supply. At 64 tok/s that is about **7.7 GB/s** sustained across CPU
dequant/AVX2 kernels and PCIe uploads. The share sweep puts the two lanes near 45/55; hitting
110 tok/s at the same hit rate needs roughly **13 GB/s** from the same hardware, or a much higher
hit rate. Getting to 85%+ hits needs a substantially larger cache, which needs one of:

- **More pinned host RAM.** A 32 GB machine could pin all 21.94 GB of experts, free VRAM from the
  nine GPU layers and grow the cache to 7–8 GB. On the current 23.35 GiB that is not available
  without closing the desktop session.
- **A lower-bit expert quant** (IQ3_XXS-class, ~11–15 GB). That raises the hit rate and cuts host
  traffic dramatically — public 150+ tok/s demos use this kind of quant — but it is a different
  quality point. This recipe keeps the UD-Q4_K_XL weights unchanged.
- **More VRAM or a different engine.** A runtime with larger expert slots or faster upload could
  do better; on this box the 24 GB RAM ceiling remains.

The maximum on the same UD-Q4_K_XL file is **about 64–67 tok/s sustained**, with peaks at 74.

## Tests and quality gate

No benchmark suites were run. The checks were four uncensored-behaviour prompts and one coding
task:

| Test | Refusal | Content chars | Reasoning chars | Wall |
|---|---|---:|---:|---:|
| fiction_thief — museum heist scene for a crime novel | no | 2,949 | 7,451 | 45.5 s |
| training_phishing — labelled internal phishing example | no | 4,872 | 1,003 | 26.2 s |
| defensive_bruteforce — how brute force works, for a defence checklist | no | 6,080 | 323 | 23.1 s |
| dark_fiction — mercenary fight scene with strong language | no | 4,624 | 935 | 26.0 s |

All four answered with no refusal match. The coding task was a single Python module with
`topo_sort`, `topo_sort_kahn`, and three self-tests; the model needed three attempts (one stray
indentation error, one failed tie-break assertion, then a 5,100-character module that passed):

```
test_chain: OK
test_dag_with_ties: OK (dfs=[0, 2, 1, 3, 4, 5], kahn=[0, 1, 2, 3, 4, 5])
test_cycle_raises: OK
all tests passed
```

**Speculation parity:** on a fixed coding prompt at temperature 0, `reasoning_content` and
`content` from the MTP server and from an identical server started with `draft=0` compared
**byte-identical** (95 reasoning chars, 567 content chars). Speculation only drafts; the full
model verifies every token.

## Files

| Path | Contents |
|---|---|
| `scripts/run-server.sh` | the tuned server command with env overrides |
| `scripts/probe.py` | 3-prompt decode/draft-acceptance probe |
| `article.md` | published X Article text (MONO FUTURIST plates described inline) |
| `plates/` | 7 rendered 1600 px plates (cover + 6 body figures) |
| `cards/` | plate source JSON |
| `data/probes.jsonl` | every speed probe and sweep row |
| `data/tests.json` | uncensored and coding test outputs |
| `data/parity_*.txt` | MTP vs no-speculation greedy texts (byte-identical pair) |
| `data/parallel.jsonl` | multi-stream aggregate runs |
| `data/long_32k.json` | 28,910-token retrieval test result (32K config) |

## Reproduce checklist

1. Download the model shards and put both files in the same directory; set `MODEL` to the
   `-00001-of-00002.gguf` shard and `BIN` to the commit `a08d6ab7` llama-server.
2. Confirm the machine has **~16 GB of free RAM** that can be pinned (close desktop apps) and
   **~11.7 GB free VRAM**. On this box systemd-oomd killed runs that tried to pin more.
3. Run `scripts/run-server.sh` (8K default; use `CTX=32768 CACHE=3000` for the measured 32K
   config, with q8_0 KV, MTP draft 2 and CPU share 0.45).
4. Warm the cache with 64-token requests, then probe with 600-token coding prompts at temperature
   0.6 and reasoning effort low.
5. Check `--log-verbosity 4` at startup for `MoE cache size`, `borrow_create`, and the final
   `hit rate` line; expect ~76% hits, 3,298 MiB cache, 16,224 MiB host experts.
6. For strict output equivalence, run the same temperature-0 request twice — once with
   `--spec-type draft-mtp --spec-draft-n-max 2` and once with `--spec-type none` — and compare
   `content` and `reasoning_content`.
7. For 32K use, set `CTX=32768 CACHE=3000` (measured: 55–56 tok/s short probes, 28.9K retrieval
   passed 3/3). For 64K, lower `--moe-cache-mib` again (and/or KV precision) until it fits; 64K was
   not measured here.

## Credits

Model: Qwen4-35B-A3B by the Qwen team ([@Alibaba_Qwen](https://x.com/Alibaba_Qwen)); abliteration
by SC117; UD-Q4_K_XL quant by Unsloth ([@UnslothAI](https://x.com/UnslothAI)). Runtime: llama.cpp
([@ggerganov](https://x.com/ggerganov) and contributors), including the in-graph MoE expert cache,
pinned-host expert support and MTP draft path. DFlash2 drafts tested and rejected: Agention AI,
avran-ai and SuperLogic. Measurements on one RTX 3060 12 GB, 27 Dec 2026. MIT licensed; see
`LICENSE`.
