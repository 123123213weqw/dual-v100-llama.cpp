#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LLAMA_SERVER=${LLAMA_SERVER:-"$ROOT/.work/build-qwen4-a3b/bin/llama-server"}
: "${MODEL:?set MODEL to the Qwen4-35B-A3B target GGUF path}"
: "${DRAFT_MODEL:=}"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-9931}
MODEL_ALIAS=${MODEL_ALIAS:-qwen4-35b-a3b}
CONTEXT=${CONTEXT:-1048576}
PARALLEL=${PARALLEL:-2}
BATCH=${BATCH:-8192}
UBATCH=${UBATCH:-1024}
KV_TYPE_K=${KV_TYPE_K:-q8_0}
KV_TYPE_V=${KV_TYPE_V:-q8_0}
SPEC_TYPE=${SPEC_TYPE:-draft-dflash2}
SPEC_DRAFT_MAX=${SPEC_DRAFT_MAX:-7}
BACKEND_SAMPLING=${BACKEND_SAMPLING:-on}

if [[ ! -x "$LLAMA_SERVER" || ! -r "$MODEL" ]]; then
    echo "llama-server must be executable and the target GGUF readable" >&2
    exit 2
fi
if [[ "$SPEC_TYPE" != none && -z "$DRAFT_MODEL" ]]; then
    echo "set DRAFT_MODEL to the matching DFlash2 GGUF path, or SPEC_TYPE=none to disable speculation" >&2
    exit 2
fi
if [[ -n "$DRAFT_MODEL" && ! -r "$DRAFT_MODEL" ]]; then
    echo "draft GGUF is not readable: $DRAFT_MODEL" >&2
    exit 2
fi
# The layer split needs two visible cards, and the draft is pinned to the second one.
GPU_RE='([0-9]+|GPU-[[:xdigit:]-]+)'
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^${GPU_RE},${GPU_RE}$ ]]; then
    echo "CUDA_VISIBLE_DEVICES must list exactly two V100 indices or GPU UUIDs" >&2
    exit 2
fi
if [[ ! "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( PORT > 65535 )); then
    echo "PORT must be in 1..65535" >&2
    exit 2
fi
if [[ ! "$CONTEXT" =~ ^[1-9][0-9]{3,6}$ ]] || (( CONTEXT < 1024 || CONTEXT > 1048576 )); then
    echo "CONTEXT must be in 1024..1048576" >&2
    exit 2
fi
if [[ ! "$PARALLEL" =~ ^[12]$ ]] || (( CONTEXT % PARALLEL != 0 )); then
    echo "PARALLEL must be 1 or 2 and divide CONTEXT" >&2
    exit 2
fi
if [[ ! "$KV_TYPE_K" =~ ^(f16|bf16|q8_0|q4_0)$ || ! "$KV_TYPE_V" =~ ^(f16|bf16|q8_0|q4_0)$ ]]; then
    echo "KV_TYPE_K and KV_TYPE_V must be one of f16, bf16, q8_0, q4_0" >&2
    exit 2
fi
if [[ "$SPEC_TYPE" != draft-dflash2 && "$SPEC_TYPE" != none ]]; then
    echo "SPEC_TYPE must be draft-dflash2 or none" >&2
    exit 2
fi
if [[ "$BACKEND_SAMPLING" != on && "$BACKEND_SAMPLING" != off ]]; then
    echo "BACKEND_SAMPLING must be on or off" >&2
    exit 2
fi

# Production profile of the validated run: layer split over both cards, DFlash2
# draft on the card that holds the output, two slots sharing the context, Q8_0 KV
# so that two 512K slots fit, and sampling on the backend. Requests with a
# grammar (tools, JSON schema) fall back to CPU sampling by themselves.
ARGS=(
    -m "$MODEL" --alias "$MODEL_ALIAS"
    --host "$HOST" --port "$PORT" --metrics
    -ngl 99 -sm layer -fa on
    -c "$CONTEXT" -np "$PARALLEL" -b "$BATCH" -ub "$UBATCH"
    -ctk "$KV_TYPE_K" -ctv "$KV_TYPE_V"
    --jinja
)
if [[ "$SPEC_TYPE" != none ]]; then
    ARGS+=(
        -md "$DRAFT_MODEL" --spec-type "$SPEC_TYPE"
        --spec-draft-n-max "$SPEC_DRAFT_MAX" --spec-draft-device CUDA1
    )
fi
if [[ "$BACKEND_SAMPLING" == on ]]; then
    ARGS+=(--backend-sampling)
fi

SERVER_DIR=$(cd "$(dirname "$LLAMA_SERVER")" && pwd)
export CUDA_VISIBLE_DEVICES
export LD_LIBRARY_PATH="$SERVER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$LLAMA_SERVER" "${ARGS[@]}" "$@"
