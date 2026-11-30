#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LLAMA_SERVER=${LLAMA_SERVER:-"$ROOT/.work/build-inkling-v100/bin/llama-server"}
: "${MODEL:?set MODEL to the Inkling Q4_K_M GGUF path}"
: "${DRAFT_MODEL:?set DRAFT_MODEL to the matching DSpark GGUF path}"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PORT=${PORT:-18102}
MODEL_ALIAS=${MODEL_ALIAS:-inkling-2-mini}
CONTEXT=${CONTEXT:-262144}

if [[ ! -x "$LLAMA_SERVER" || ! -r "$MODEL" || ! -r "$DRAFT_MODEL" ]]; then
    echo "llama-server must be executable and both GGUFs readable" >&2
    exit 2
fi
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]]; then
    echo "Select exactly one V100 index or GPU UUID per replica" >&2
    exit 2
fi
if [[ ! "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( PORT > 65535 )); then
    echo "PORT must be in 1..65535" >&2
    exit 2
fi
if [[ ! "$CONTEXT" =~ ^[1-9][0-9]{3,5}$ ]] || (( CONTEXT < 1024 || CONTEXT > 262144 )); then
    echo "CONTEXT must be in 1024..262144" >&2
    exit 2
fi

# Pin the production switches. Unset diagnostic/experimental overrides.
unset GGML_CUDA_VOLTA_PREFILL_Q4_TAIL_DIAGNOSTIC GGML_CUDA_VOLTA_PREFILL_FA32 \
    GGML_CUDA_VOLTA_PREFILL_MMQ_LAYOUT GGML_CUDA_VOLTA_PREFILL_Q4_SHORT_TAILS \
    LLAMA_EXPERIMENTAL_VERIFY_LAZY_CLONE
case "${INKLING_MMQ_MODE:-short-tails}" in
    native) ;;
    tiled64) export GGML_CUDA_VOLTA_PREFILL_MMQ_LAYOUT=1 ;;
    short-tails) export GGML_CUDA_VOLTA_PREFILL_Q4_SHORT_TAILS=1 ;;
    *) echo "INKLING_MMQ_MODE must be native, tiled64 or short-tails" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES GGML_CUDA_VOLTA_MOE_PREFILL_J=64 \
    GGML_CUDA_VOLTA_DEPTH_MIX=1 GGML_CUDA_VOLTA_MOE_GROUP_ROUTES=1 \
    LLAMA_DSPARK_GREEDY_GRAPH=1 GGML_CUDA_VOLTA_PREFILL_FA_BITMAP=1 \
    LLAMA_EXPERIMENTAL_TARGET_SAMPLER_LOG=1

exec "$LLAMA_SERVER" -m "$MODEL" -md "$DRAFT_MODEL" --alias "$MODEL_ALIAS" \
    --host 127.0.0.1 --port "$PORT" --metrics --log-verbosity 4 \
    -c "$CONTEXT" -np 1 -fa on -ngl 99 -sm none --fit off \
    -b 8192 -ub 2048 -ctk f16 -ctv f16 --jinja \
    --spec-type draft-dspark --spec-draft-n-max 3 --backend-sampling \
    --spec-draft-sampling greedy --spec-draft-n-ubatch 256
