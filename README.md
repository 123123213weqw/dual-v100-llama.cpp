# dual-v100-llama.cpp

Reproducible `llama.cpp` kernel and runtime lab for **two NVIDIA Tesla V100
GPUs (SM70)**. The target workload is single-user, long-context decode with
tensor parallelism. Qwen3.8-27B is the first validated model; **Edge0-145B and
Inkling 2 Mini are next**.

This is a thin patch and benchmark layer over a pinned upstream revision, not a
permanent fork: every performance claim ships with a commit pin, identical
server arguments, and a documented rollback.

> **Want a different GPU, model, or quantization covered?**
> [Open an issue](https://github.com/123123213weqw/dual-v100-llama.cpp/issues/new)
> and describe what you want to run — see
> [Requesting support](#requesting-support).

## Validated results

| Milestone | Configuration | Measured |
|---|---|---|
| [2026-08-29 production](docs/production-2026-08-29.zh-CN.md) | Qwen3.8-27B-Uncensored Q8_0, split `1,1`, 262144 ctx, F16 KV, MTP draft 3 | **833.37** prompt / **43.34** decode tok/s @ 116,934 tokens |
| [2026-10-01 communication](docs/benchmark-dual-v100-2026-10-01.zh-CN.md) | matched precision, same production profile | +4.01% @ 32K, +3.04% @ 128K, +3.88% @ 255K decode |
| [2026-08-16 operator](docs/benchmark-2026-08-16.zh-CN.md) | split `1,1`, 262144 ctx, Flash Attention, F16 KV, MTP draft 3 | 57.677 / 62.421 tok/s short / 71K vs 57.400 / 61.747 baseline |
| [single V100](docs/benchmark-sm70-tuning-2026-08-18.zh-CN.md) | Q4_K_M, 262144 ctx, Q4_0 KV, MTP draft 1, 1380 MHz | 44.201 tok/s short; **13.001** tok/s @ 255K with SM70 GQA×2 (+3.04%) |

DFlash2 was A/B'd against MTP on the production fixture (607.82 prompt / 33.00
decode tok/s) and lost, so MTP stays the default. Raw summaries live in
[`results/`](results/), and the production communication overlay is
[`config/sm70-matched-allreduce.sh`](config/sm70-matched-allreduce.sh).

## Planned support

Neither target is validated here yet. Both will ship as dated reports under the
same evidence standard as the results above.

- **Edge0-145B** (`edge0-strata`) — 145B latent MoE, ~10.12B active parameters,
  256K context. The official stack targets compute capability 7.5+ with CUDA 13,
  so SM70 needs a community path: build with CUDA 12.x and
  `-DCMAKE_CUDA_ARCHITECTURES=70`, run with `STRATA_SM70_TABLE=1`. We will
  publish dual-V100 prefill/decode numbers and keep the result marked
  experimental until it is stable.
- **Inkling 2 Mini** — 26.4B MoE, ~3.4B active parameters, multimodal,
  Apache-2.0. Upstream `llama.cpp` supports it, and `UD-Q4_K_XL` (~17.6 GB) fits
  a single 32 GB V100, which makes it the next MTP and speculative-decoding
  target on this rig.

## Requesting support

Open an issue with:

- GPU model and VRAM (e.g. 2x V100-SXM2-32GB), driver and CUDA versions;
- model, quantization, and target context length;
- the command you run today, plus decode and prefill tok/s;
- whether you can rerun a baseline for comparison.

We will answer whether it is feasible on this two-V100 rig and what evidence we
need. Requests that ship a reproducible baseline move first.

## Quick start

```bash
# Isolated checkout under .work/ with the patch stack applied.
./scripts/prepare-source.sh operator-subvocab

# Run on a CUDA build host with SM70 support.
./scripts/build-sm70.sh .work/llama.cpp-operator-subvocab .work/build-operator-subvocab

# Configure model paths without committing them.
cp config/qwen3.8-27b.env.example .env && $EDITOR .env

CONFIG=.env BUILD_DIR=.work/build-operator-subvocab ./scripts/run-server.sh
```

Single-V100 Docker profile: `./scripts/deploy-single-v100-docker.sh`.

Remote build, default host `WZU_Server`:

```bash
REMOTE=WZU_Server ./scripts/remote-build.sh operator-subvocab

GGML_CUDA_FATTN_VEC_GQA_HEADS=2 \
  REMOTE=WZU_Server ./scripts/remote-build.sh operator-subvocab-tuning
```

Benchmark the native endpoint, or the chat endpoint with `--chat`:

```bash
python3 benchmarks/llama_native_bench.py --url http://127.0.0.1:8000 \
  --prompt-file benchmarks/prompts/short.txt --n-predict 512 --runs 3 \
  --output results/raw/operator-short.jsonl
```

Full-context fixture for capacity runs:

```bash
python3 benchmarks/generate_repeated_prompt.py \
  --output /tmp/context-255k.txt --repeats 255000
```

## Patch variants

| Patch | Adds |
|---|---|
| `safe` | multi-block CUDA ARGMAX; serialized multi-ubatch MTP decode |
| `operator` | `safe` plus row-per-warp `GATED_DELTA_NET` |
| `mtp-subvocab` | optional MTP-only proposal-head slice (`LLAMA_MTP_SUBVOCAB=131072`) with full-vocabulary target verification |
| `sm70-tuning` | FA/GDN launch geometry knobs; opt-in two-query-head GQA path (`GGML_CUDA_FATTN_VEC_GQA_HEADS=2`) |

`safe` is byte-identical to the pinned baseline; `operator` changes
floating-point reduction order and is covered by CUDA-versus-CPU reference
tests.

## Optimization contract

Every change must include:

1. an upstream commit pin;
2. baseline and candidate runs with identical server arguments;
3. short and long-context measurements;
4. per-GPU memory data;
5. an operator reference test or deterministic output comparison;
6. a documented rollback path.

## Scope

In scope: SM70 decode kernels, tensor-parallel overhead on exactly two GPUs,
MTP/speculative correctness and acceptance, KV-cache trade-offs, and long-context
profiling automation. Out of scope for now: high-concurrency serving, training,
and optimization claims without 2x V100 measurements.

## Docs and license

[Architecture](docs/architecture.md) · [Roadmap](docs/roadmap.md) ·
[Contributing](CONTRIBUTING.md)

Documentation and orchestration here are MIT licensed. Patch code is derived
from or forward-ports work proposed to `llama.cpp`; see
[`docs/attribution.md`](docs/attribution.md) and the upstream license.
