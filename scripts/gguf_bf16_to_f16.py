#!/usr/bin/env python3
"""Convert the BF16 tensors of a GGUF file to F16 and prove that nothing else changed.

V100 has no BF16 tensor core, so BF16 weights cannot take the batched tensor-core matmul
that F16 weights use; with the 8-row verification batches of speculative decoding they run
on the per-row vector path instead. BF16 has 7 explicit mantissa bits and F16 has 10, so
every value inside the normal F16 range converts exactly. Both types store two bytes per
weight: tensor sizes and data offsets stay the same, and only the type field of each
converted tensor and its data may differ.

The intended input is a Qwen4-35B-A3B Q6_K GGUF whose hyper-connection tensors are stored
as BF16 next to the quantized tensors. Nothing is requantized.

After writing the output the script verifies it:
  1. every tensor keeps its name, shape, size and data offset, and only the BF16 tensors
     change their type;
  2. each converted tensor equals the BF16 values read as FP32; the only tolerated
     difference is the rounding of values below the normal F16 range, where the absolute
     error may not exceed half of the smallest F16 subnormal (2^-25);
  3. a whole-file byte comparison in which only the type fields and the converted tensor
     spans are allowed to differ.
The exit status is non-zero when any other difference exists.

Needs numpy and the `gguf` package: `pip install gguf`, or pass the `gguf-py` directory of a
llama.cpp checkout with `--gguf-py`. Validated with the `gguf-py` of the pinned revision of
the qwen4-a3b profile.

Examples:
    python3 -I gguf_bf16_to_f16.py model-Q6_K.gguf model-Q6_K-f16hc.gguf
    python3 -I gguf_bf16_to_f16.py model-Q6_K.gguf model-Q6_K-f16hc.gguf --verify-only
"""

import argparse
import os
import struct
import sys

GGML_F16, GGML_BF16 = 1, 30
CHUNK = 256 << 20
HALF_SMALLEST_F16_SUBNORMAL = 2.0 ** -25  # largest absolute error a correctly rounded F16 value can have


def load_reader(gguf_py):
    if gguf_py:
        sys.path.insert(0, os.path.abspath(gguf_py))
    try:
        import numpy as np
        from gguf import GGUFReader
    except ImportError as exc:
        sys.exit("cannot import numpy or the gguf package (%s); try --gguf-py <llama.cpp>/gguf-py" % exc)
    return np, GGUFReader


def to_f16(np, buf):
    u16 = np.frombuffer(buf, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float16).tobytes()


def type_field_offset(tensor):
    """Offset of the 4-byte tensor type field: after the name, n_dims and the dimensions."""
    return int(tensor.field.offset) + 8 + len(tensor.name.encode("utf-8")) + 4 + 8 * len(tensor.shape)


def convert(np, GGUFReader, src, dst):
    reader = GGUFReader(src)
    conv = [t for t in reader.tensors if int(t.tensor_type) == GGML_BF16]
    print("input tensors: %d, of which BF16: %d (%.1f MB)" % (
        len(reader.tensors), len(conv), sum(t.n_bytes for t in conv) / 1e6), flush=True)
    if not conv:
        sys.exit("the file has no BF16 tensors")

    patches = {}
    with open(src, "rb") as f:
        for t in reader.tensors:
            if int(t.tensor_type) != GGML_BF16:
                continue
            pos = type_field_offset(t)
            f.seek(pos)
            if f.read(4) != struct.pack("<I", GGML_BF16):
                sys.exit("type field offset is wrong for tensor %s" % t.name)
            patches[pos] = struct.pack("<I", GGML_F16)

    size = os.path.getsize(src)
    convset = set(t.name for t in conv)
    spans, cur = [], 0
    for t in sorted(reader.tensors, key=lambda t: t.data_offset):
        a, b = int(t.data_offset), int(t.data_offset) + t.n_bytes
        if a < cur or b > size:
            sys.exit("tensor span is not sane: %s [%d, %d)" % (t.name, a, b))
        if a > cur:
            spans.append((cur, a, False))
        spans.append((a, b, t.name in convset))
        cur = b
    if cur < size:
        spans.append((cur, size, False))
    n_copy = sum(b - a for a, b, c in spans if not c)
    n_conv = sum(b - a for a, b, c in spans if c)
    print("copy plan: %.2f GB as-is, %.2f GB converted, %.2f GB output" % (
        n_copy / 1e9, n_conv / 1e9, size / 1e9), flush=True)
    assert n_copy + n_conv == size

    with open(src, "rb") as fi, open(dst, "wb") as fo:
        for a, b, is_conv in spans:
            fi.seek(a)
            done = 0
            while done < b - a:
                buf = fi.read(min(CHUNK, b - a - done))
                if not buf:
                    sys.exit("short read in span [%d, %d)" % (a, b))
                if is_conv:
                    fo.write(to_f16(np, buf))
                else:
                    if any(a + done <= p < a + done + len(buf) for p in patches):
                        ba = bytearray(buf)
                        for p, v in patches.items():
                            if a + done <= p < a + done + len(buf):
                                ba[p - (a + done):p - (a + done) + 4] = v
                        buf = bytes(ba)
                    fo.write(buf)
                done += len(buf)
        fo.flush()
        os.fsync(fo.fileno())


def verify(np, GGUFReader, src, dst):
    reader, reader2 = GGUFReader(src), GGUFReader(dst)
    if len(reader2.tensors) != len(reader.tensors):
        sys.exit("tensor count differs")
    old = {t.name: t for t in reader.tensors}
    convset = set(t.name for t in reader.tensors if int(t.tensor_type) == GGML_BF16)
    types = {}
    for t in reader2.tensors:
        o = old[t.name]
        want = GGML_F16 if o.name in convset else int(o.tensor_type)
        if not (int(t.tensor_type) == want and t.n_bytes == o.n_bytes and int(t.data_offset) == int(o.data_offset)
                and list(t.shape) == list(o.shape)):
            sys.exit("tensor differs from the expectation: %s" % t.name)
        types[int(t.tensor_type)] = types.get(int(t.tensor_type), 0) + 1
    print("tensor type counts (converted file): %s" % dict(sorted(types.items())), flush=True)

    n_el = n_diff = n_bad = 0
    max_err = 0.0
    for t in reader2.tensors:
        if t.name not in convset:
            continue
        o = old[t.name]
        a = o.data.reshape(-1).view(np.uint16).astype(np.uint32) << 16  # BF16 bits read as FP32
        a = a.view(np.float32)
        b = t.data.reshape(-1).astype(np.float32)
        if a.shape != b.shape:
            sys.exit("element count differs for tensor %s" % t.name)
        if not np.all(np.isfinite(b)):
            sys.exit("non-finite value in converted tensor %s (F16 overflow)" % t.name)
        d = a != b
        n_el += a.size
        n_diff += int(d.sum())
        if d.any():
            err = np.abs(a[d].astype(np.float64) - b[d].astype(np.float64))
            max_err = max(max_err, float(err.max()))
            n_bad += int((err > HALF_SMALLEST_F16_SUBNORMAL).sum())
    print("converted tensors: %d, %d values: %d bit-identical, %d rounded (below the normal F16 range), "
          "%d wrong, max absolute error %.3e" % (len(convset), n_el, n_el - n_diff, n_diff, n_bad, max_err),
          flush=True)
    if n_bad:
        print("%d converted values differ by more than the F16 rounding of a subnormal result" % n_bad, flush=True)

    allow = []
    for t in reader.tensors:
        if t.name not in convset:
            continue
        allow.append((int(t.data_offset), int(t.data_offset) + t.n_bytes))
        p = type_field_offset(t)
        if p + 4 > int(t.data_offset):
            sys.exit("type field lies outside the tensor info: %s" % t.name)
        allow.append((p, p + 4))
    allow.sort()
    size = os.path.getsize(src)
    if os.path.getsize(dst) != size:
        sys.exit("file size differs")
    bad = shown = 0
    with open(src, "rb") as fi, open(dst, "rb") as fo:
        pos = ai = 0
        while pos < size:
            n = min(CHUNK, size - pos)
            xs, ys = fi.read(n), fo.read(n)
            if len(xs) != n or len(ys) != n:
                sys.exit("short read at %d" % pos)
            neq = np.frombuffer(xs, dtype=np.uint8) != np.frombuffer(ys, dtype=np.uint8)
            while ai < len(allow) and allow[ai][1] <= pos:
                ai += 1
            j = ai
            while j < len(allow) and allow[j][0] < pos + n:
                a, b = max(allow[j][0], pos), min(allow[j][1], pos + n)
                if a < b:
                    neq[a - pos:b - pos] = False
                j += 1
            c = int(neq.sum())
            if c:
                bad += c
                if shown < 8:
                    print("unexpected difference at offset %d" % (pos + int(np.flatnonzero(neq)[0])), flush=True)
                    shown += 1
            pos += n
    print("whole-file byte comparison of %.2f GB: %d bytes differ outside the %d allowed spans" % (
        size / 1e9, bad, len(allow)), flush=True)
    if bad or n_bad:
        sys.exit("verification failed")
    print("verification passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="input GGUF")
    parser.add_argument("dest", help="output GGUF (must not exist unless --verify-only)")
    parser.add_argument("--gguf-py", help="gguf-py directory of a llama.cpp checkout")
    parser.add_argument("--verify-only", action="store_true",
                        help="do not convert, only verify an existing output against the source")
    args = parser.parse_args()
    src, dst = os.path.abspath(args.source), os.path.abspath(args.dest)
    if not os.path.isfile(src):
        parser.error("source file not found: %s" % src)
    if src == dst:
        parser.error("source and destination are the same file")
    if not args.verify_only and os.path.exists(dst):
        parser.error("destination already exists, remove it first: %s" % dst)

    np, GGUFReader = load_reader(args.gguf_py)
    if not args.verify_only:
        convert(np, GGUFReader, src, dst)
    verify(np, GGUFReader, src, dst)


if __name__ == "__main__":
    main()
