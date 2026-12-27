#!/usr/bin/env bash
# Qwen4-35B-A3B Uncensored on one RTX 3060 12 GB — tuned llama.cpp server.
# Usage: ./run-server.sh            (foreground; Ctrl-C stops)
# Env overrides: MODEL BIN CTX CACHE DRAFT THREADS CPU_SHARE PORT
set -euo pipefail

BIN="${BIN:-$HOME/llama.cpp/build-cuda/bin/llama-server}"
MODEL="${MODEL:-$HOME/.cache/llama-models/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf}"
CTX="${CTX:-8192}"
CACHE="${CACHE:-3300}"
DRAFT="${DRAFT:-2}"
THREADS="${THREADS:-8}"
CPU_SHARE="${CPU_SHARE:-0.45}"
PORT="${PORT:-8091}"
CACHE_RAM="${CACHE_RAM:-2048}"
CTX_CHECKPOINTS="${CTX_CHECKPOINTS:-8}"
LOAD_MODE="${LOAD_MODE:-dio}"

[ -f "$MODEL" ] || { echo "model not found: $MODEL (set MODEL=...; the second GGUF shard is read automatically)" >&2; exit 1; }
[ -x "$BIN" ] || { echo "llama-server not found: $BIN (set BIN=..., build at commit a08d6ab7 with CUDA)" >&2; exit 1; }

exec "$BIN" -m "$MODEL" \
  -c "$CTX" -np 1 --cache-ram "$CACHE_RAM" --ctx-checkpoints "$CTX_CHECKPOINTS" \
  -t "$THREADS" -tb "$THREADS" --load-mode "$LOAD_MODE" -dev CUDA0 -ngl all --fit off \
  -b 1024 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 --jinja \
  --reasoning on --reasoning-preserve --no-mmproj --op-offload \
  -ot 'per_layer_token_embd=CPU,blk\.(9|1[0-9]|2[0-9]|3[0-9])\.ffn_.*exps\.weight=CPU' -lzm on \
  --moe-cache-mib "$CACHE" --moe-cache-cpu-share "$CPU_SHARE" \
  --spec-type draft-mtp --spec-draft-n-max "$DRAFT" \
  --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 \
  --host 127.0.0.1 --port "$PORT" --log-verbosity 3
