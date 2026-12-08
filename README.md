# qwen-v100-llama.cpp

Reproducible `llama.cpp` kernel and runtime lab for **two NVIDIA Tesla V100
GPUs (SM70)**. The target workload is single-user, long-context decode with
tensor parallelism (Qwen3.8-27B), a layer split plus a DFlash2 draft
(Qwen4-35B-A3B), or independent replicas (Inkling 2 Mini). **Edge0-145B** is
planned.

This is a thin patch and benchmark layer over a pinned upstream revision, not a
permanent fork: every performance claim ships with a commit pin, identical
server arguments, and a documented rollback.

> **Want a different GPU, model, or quantization covered?**
> [Open an issue](https://github.com/123123213weqw/qwen-v100-llama.cpp/issues/new)
> and describe what you want to run — see
> [Requesting support](#requesting-support).

## Validated results

| Milestone | Configuration | Measured |
|---|---|---|
| [2026-08-29 production](docs/production-2026-08-29.zh-CN.md) | Qwen3.8-27B-Uncensored Q8_0, split `1,1`, 262144 ctx, F16 KV, MTP draft 3 | **833.37** prompt / **43.34** decode tok/s @ 116,934 tokens |
| [2026-10-01 communication](docs/benchmark-dual-v100-2026-10-01.zh-CN.md) | matched precision, same production profile | +4.01% @ 32K, +3.04% @ 128K, +3.88% @ 255K decode |
| [2026-08-16 operator](docs/benchmark-2026-08-16.zh-CN.md) | split `1,1`, 262144 ctx, Flash Attention, F16 KV, MTP draft 3 | 57.677 / 62.421 tok/s short / 71K vs 57.400 / 61.747 baseline |
| [single V100](docs/benchmark-sm70-tuning-2026-08-18.zh-CN.md) | Q4_K_M, 262144 ctx, Q4_0 KV, MTP draft 1, 1380 MHz | 44.201 tok/s short; **13.001** tok/s @ 255K with SM70 GQA×2 (+3.04%) |
| [Qwen4-35B-A3B / DFlash2](docs/qwen4-35b-a3b-dual-v100-2026-12-07.zh-CN.md) with the [fused follow-up](docs/qwen4-35b-a3b-fused-2026-12-08.zh-CN.md) | Uncensored Q6_K with F16 hyper-connection tensors, layer split over two V100 PCIe 32 GiB, DFlash2 draft 7 on the second card, 2 × 512K slots, Q8_0 KV, backend sampling | **208.0** decode tok/s on structured-output tasks with `qwen4-a3b-fused` (2.9× no speculation, +24% over baseline + DFlash2); **2665** / **1901** prefill and **126** / **105** decode tok/s @ 8K / 64K with `-ub 2048`, and 287 tok/s for two concurrent requests, all three on the first stack |
| [Inkling / DSpark](docs/inkling-v100-2026-11-30.zh-CN.md) | Inkling 2 Mini Unbound v3 Q4_K_M, one replica per V100 PCIe 32 GiB, 262144 ctx, F16 KV, DSpark draft 3 | Both cards accepted 261,120 cold input + 16 output tokens each: **447–455** prefill / **52.8–53.3** decode tok/s per card |

DFlash2 was A/B'd against MTP on the Qwen fixture (607.82 prompt / 33.00
decode tok/s) and lost, so MTP stays the Qwen3.8-27B default. On
Qwen4-35B-A3B it is the other way round: DFlash2 gives 2.4× over no
speculation and the MTP draft does not fit at long context, see the
[Qwen4 profile](docs/qwen4-35b-a3b-dual-v100-2026-12-07.zh-CN.md). Summaries live in
[`results/`](results/), and the production communication overlay is
[`config/sm70-matched-allreduce.sh`](config/sm70-matched-allreduce.sh).

## Planned support

- **Edge0-145B** (`edge0-strata`) — 145B latent MoE, ~10.12B active parameters,
  256K context. The official stack targets compute capability 7.5+ with CUDA 13,
  so SM70 needs a community path: build with CUDA 12.x and
  `-DCMAKE_CUDA_ARCHITECTURES=70`, run with `STRATA_SM70_TABLE=1`. We will
  publish dual-V100 prefill/decode numbers and keep the result marked
  experimental until it is stable.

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

For Inkling, use [the separate source pin, SM70 build, and replica runner](docs/inkling-v100-2026-11-30.zh-CN.md).
For Qwen4-35B-A3B, use [its source pin, SM70 build, and dual-card runner](docs/qwen4-35b-a3b-dual-v100-2026-12-07.zh-CN.md).
The faster [`qwen4-a3b-fused`](docs/qwen4-35b-a3b-fused-2026-12-08.zh-CN.md) stack uses the same
runner with `LLAMA_SERVER=.work/build-qwen4-a3b-fused/bin/llama-server`.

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
| `inkling-v100` | independent upstream pin, Volta indexed FA and narrow-row pad, SM70 MoE prefill/decode and DSpark greedy graph |
| `qwen4-a3b-baseline` | independent upstream pin (a revision of PR #33695 with Qwen4 DFlash2 support), no patches |
| `qwen4-a3b` | the same pin plus parallel sampling of speculative verification batches (and a greedy CPU fast path that `llama-server` requests never trigger); only active without `--backend-sampling` |
| `qwen4-a3b-fused` | `qwen4-a3b` plus hyper-connection small-kernel fusion, argmax-only backend sampling for greedy chains with a multi-block CUDA ARGMAX, and a narrowed token export; +4.3% decode at temperature 0 |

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

In scope: SM70 prefill and decode kernels, two-GPU tensor parallelism or
independent replicas, speculative correctness and acceptance, KV-cache trade-offs,
and long-context profiling automation. Out of scope for now: high-concurrency
serving, training, and optimization claims without V100 measurements.

## Docs and license

[Architecture](docs/architecture.md) · [Roadmap](docs/roadmap.md) ·
[Contributing](CONTRIBUTING.md)

Documentation and orchestration here are MIT licensed. Patch code is derived
from or forward-ports work proposed to `llama.cpp`; see
[`docs/attribution.md`](docs/attribution.md) and the upstream license.
