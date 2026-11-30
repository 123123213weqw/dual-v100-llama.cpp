#!/usr/bin/env python3
"""Run a cold, exact-token prefill on an isolated Inkling replica. Logs only timings and hashes."""

import argparse
import hashlib
import json
import struct
import time
import urllib.request
from pathlib import Path


def corpus(root):
    sources = [p for d in ("src", "include", "common", "ggml", "tests")
               for p in (root / d).rglob("*") if p.is_file()]
    chunks = []
    chars = 0
    for p in sorted(sources):
        name = p.relative_to(root).as_posix()
        if (p.suffix not in {".c", ".cpp", ".h", ".hpp", ".cu", ".cuh"}
                or "template-instances/" in name or p.is_symlink()
                or any(part.startswith(".") for part in p.relative_to(root).parts)
                or not 300 <= p.stat().st_size <= 550_000):
            continue
        raw = p.read_bytes()
        if b"\0" in raw:
            continue
        try:
            src = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        chunks.append(f"\n\n// File: {name}\n{src}")
        chars += len(src)
        if chars >= 3_400_000:
            break
    if chars < 2_700_000:
        raise ValueError("Not enough usable C/C++/CUDA source; see the profile's fixture instructions")
    return "".join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18102")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--input-tokens", type=int, default=261_120)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--expect-source-sha256")
    args = parser.parse_args()
    if min(args.input_tokens, args.output_tokens) <= 0:
        parser.error("Token counts must be positive")

    def post(route, obj):
        req = urllib.request.Request(args.url.rstrip("/") + route, data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=args.timeout)

    text = corpus(args.source)
    source_sha = hashlib.sha256(text.encode()).hexdigest()
    if args.expect_source_sha256 and args.expect_source_sha256 != source_sha:
        parser.error(f"Source corpus differs: {source_sha}")
    with post("/tokenize", {"content": text, "add_special": True}) as response:
        tokens = json.load(response)["tokens"][:args.input_tokens]
    if len(tokens) != args.input_tokens:
        parser.error("Fixture produced too few tokens")
    input_sha = hashlib.sha256(struct.pack("<" + "I" * len(tokens), *tokens)).hexdigest()
    args_json = dict(prompt=tokens, n_predict=args.output_tokens, stream=True, cache_prompt=False,
                     ignore_eos=True, temperature=0.0, seed=20261129, timings_per_token=True)
    first = final = None
    output_hash = hashlib.sha256()
    start = time.monotonic()
    with post("/completion", args_json) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError("Inference server returned an error event")
            if s := event.get("content"):
                if first is None:
                    first = time.monotonic() - start
                output_hash.update(s.encode())
            if event.get("stop"):
                final = event
    if first is None or final is None or final.get("truncated"):
        raise RuntimeError("Missing or truncated inference result")
    t = final["timings"]
    if (t.get("cache_n"), t.get("prompt_n"), t.get("predicted_n")) != (0, args.input_tokens, args.output_tokens):
        raise RuntimeError("Cold prefill, input or output length did not match the request")
    print(json.dumps(dict(source_sha256=source_sha, input_sha256=input_sha,
                          output_sha256=output_hash.hexdigest(), ttft_s=first,
                          wall_s=time.monotonic() - start, **t), sort_keys=True))


if __name__ == "__main__":
    main()
