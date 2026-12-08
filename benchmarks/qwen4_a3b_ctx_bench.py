#!/usr/bin/env python3
"""Long-context benchmark against a running llama.cpp server.

A growing prompt is sent to /v1/chat/completions: the first `cut` characters of a filler
text followed by a fixed code-generation instruction, so each request shares its prefix
with the previous one and only the new tail has to be prefilled. At every target context
length the script records the prefill rate of the new tokens, the decode rate of the
generated answer and the draft acceptance, which gives both the cold-prefill curve and the
decode-versus-context curve in one pass.

The filler text is whatever is passed with --source (about 4.2 million characters were
needed to reach one million tokens with the corpus of the validated run). The instruction
is kept verbatim from the validated runs so that the decode rates stay comparable.

The script never starts a server and needs an idle one: it occupies a slot for the whole
run. It appends one JSON line per target to <output-dir>/ctxbench-<label>.jsonl.
"""

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

TARGETS = [4096, 8192, 16384, 32768, 65536, 98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576]
OVERHEAD = 95  # tokens taken by the chat template and the instruction
# kept verbatim from the validated runs
INSTRUCTION = ("\n\n以上内容可以忽略。请用 Python 写一个完整的命令行待办事项管理程序，支持添加、删除、列出、按优先级排序、"
               "标记完成、保存到 JSON 文件，带完整的类型注解、异常处理和 docstring，并给出使用示例。只输出代码，不要解释。")
CALIBRATION_CHARS = 200_000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:9931")
    parser.add_argument("--model", default="qwen4-35b-a3b", help="model alias served by the server")
    parser.add_argument("--label", required=True, help="server configuration label used in the file name")
    parser.add_argument("--source", type=Path, required=True, help="filler text file, UTF-8")
    parser.add_argument("--max-target", type=int, default=1048576, help="largest target context in tokens")
    parser.add_argument("--gen", type=int, default=256, help="tokens generated at every target")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=10800)
    parser.add_argument("--output-dir", type=Path, default=Path("results/raw/qwen4-a3b"))
    args = parser.parse_args()
    if args.max_target <= 0 or args.gen <= 0:
        parser.error("--max-target and --gen must be positive")

    base = args.url.rstrip("/")
    url = base + "/v1/chat/completions"
    targets = [t for t in TARGETS if t <= args.max_target]
    if args.max_target not in targets:
        targets.append(args.max_target)

    text = args.source.read_text(encoding="utf-8")
    nchar = len(text)

    def post(route, body):
        req = urllib.request.Request(base + route, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=args.timeout).read())

    # estimate how many characters one token takes, so that the first target is hit closely
    sample = text[:CALIBRATION_CHARS]
    tokens_per_char = len(post("/tokenize", {"content": sample})["tokens"]) / float(len(sample))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    record = args.output_dir / ("ctxbench-%s.jsonl" % args.label)
    print("== %s: %s, model %s, source %d characters, %d tokens generated per target ==" % (
        args.label, url, args.model, nchar, args.gen), flush=True)
    cum = 0            # prompt tokens of the previous request
    cum_chars = 0      # filler characters used by the previous request
    prefill_time = 0.0
    no_reuse = 0
    t_all0 = time.time()

    with record.open("a", encoding="utf-8") as sink:
        def save(row):
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()

        for target in targets:
            tokens_per_char = ((cum - OVERHEAD) / float(cum_chars)) if cum_chars else tokens_per_char
            cut = int(min(nchar, max(cum_chars + 1, (target - OVERHEAD) / tokens_per_char)))
            body = {"model": args.model, "stream": False, "max_tokens": args.gen, "temperature": args.temperature,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": text[:cut] + INSTRUCTION}]}
            t0 = time.time()
            try:
                resp = post("/v1/chat/completions", body)
            except urllib.error.HTTPError as exc:
                msg = "HTTP %d %s" % (exc.code, exc.read()[:300].decode("utf-8", "replace"))
                print("target %d: %s" % (target, msg), flush=True)
                save({"target": target, "error": msg})
                break
            except Exception as exc:
                print("target %d: request failed %r" % (target, exc), flush=True)
                save({"target": target, "error": repr(exc)[:300]})
                break
            wall = time.time() - t0
            if "error" in resp:
                print("target %d: server error %s" % (target, str(resp["error"])[:300]), flush=True)
                save({"target": target, "error": str(resp["error"])[:300]})
                break
            tm = resp.get("timings", {})
            usage = resp.get("usage", {})
            pn = tm.get("prompt_n") or 0                       # tokens prefilled by this request
            total = usage.get("prompt_tokens") or (cum + pn)   # tokens of the whole prompt
            pms = tm.get("prompt_ms") or 0
            n = tm.get("predicted_n") or 0
            dok = tm.get("draft_n_accepted") or 0
            dn = tm.get("draft_n") or 0
            reused = total - pn
            if total > 20000 and reused < 0.5 * (total - cum):   # most of the new tail missed the cache
                no_reuse += 1
                prefill_time = pms / 1000.0
            else:
                prefill_time += pms / 1000.0
            out = resp["choices"][0]["message"].get("content") or ""
            row = {"target": target, "ctx": total, "chars": cut, "prompt_total": total, "prompt_processed": pn,
                   "prompt_ms": pms, "prefill_tps": (pn / pms * 1000.0) if pms else None, "reused": reused,
                   "cum_prefill_s": prefill_time, "eff_prefill_tps": (total / prefill_time) if prefill_time else None,
                   "n": n, "tps": tm.get("predicted_per_second"), "draft_n": dn, "draft_ok": dok,
                   "al": (n / float(n - dok)) if (dok and n > dok) else None, "wall": wall,
                   "finish": resp["choices"][0].get("finish_reason"),
                   "code": ("```" in out or "def " in out)}
            save(row)
            print("target %8d | context %8d | prefilled %7d @ %6.0f tok/s (%6.1fs from cold, %5.0f tok/s effective) | "
                  "decoded %3d @ %6.1f tok/s, %4.2f tok/step | reused %8d | %s | %.0fs" % (
                      target, total, pn, row["prefill_tps"] or 0, prefill_time, row["eff_prefill_tps"] or 0,
                      n, row["tps"] or 0, row["al"] or 1.0, reused,
                      "ok" if row["code"] else "output does not look like code", wall), flush=True)
            cum, cum_chars = total, cut
            if cut >= nchar and total < target - 5000:
                print("source text exhausted at %d context tokens, stopping" % total, flush=True)
                break

    print("\n== %s summary (%.0f minutes, cache misses %d) ==" % (args.label, (time.time() - t_all0) / 60.0, no_reuse),
          flush=True)
    print("  %9s  %10s  %9s  %10s  %9s  %8s  %6s" % ("context", "prefilled", "prefill", "cold s", "effective",
                                                      "decode", "t/step"))
    for line in record.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "error" in r:
            print("  target %d failed" % r["target"])
            continue
        print("  %9d  %10d  %9.0f  %10.1f  %9.0f  %8.1f  %6.2f" % (
            r["ctx"], r["prompt_processed"], r["prefill_tps"] or 0, r["cum_prefill_s"], r["eff_prefill_tps"] or 0,
            r["tps"] or 0, r["al"] or 1.0))


if __name__ == "__main__":
    main()
