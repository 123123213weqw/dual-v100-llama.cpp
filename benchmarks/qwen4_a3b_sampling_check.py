#!/usr/bin/env python3
"""Functional check of sampling paths against a running llama.cpp server.

Five short prompts are generated under three sampling settings (greedy, greedy with a
repetition penalty, temperature sampling with a fixed seed). In `ref` mode the answers are
stored as the reference; in `cmp` mode the answers are generated again and compared word by
word with the reference. Use it to show that a server change leaves sampling untouched, for
example before and after enabling --backend-sampling.

`cmp` mode also checks that temperature sampling with a fixed seed repeats itself, that
logprobs are returned, and that a JSON-schema request produces valid JSON.

The prompts are fixed short instructions; nothing from a conversation is used.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

PROMPTS = [
    "用 Python 写一个快速排序，带注释。",
    "Explain how a hash map works in three short paragraphs.",
    "写一首关于春天的短诗。",
    "9.11 和 9.9 哪个大？说明理由。",
    "把下面这句话翻译成英文：今天的天气很好，适合出去散步。",
]
SETTINGS = [
    ("greedy", {"temperature": 0}),
    ("greedy+rep-penalty", {"temperature": 0, "repetition_penalty": 1.2}),
    ("temperature", {"temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": 42}),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:9931")
    parser.add_argument("--model", default="qwen4-35b-a3b", help="model alias served by the server")
    parser.add_argument("--mode", choices=("ref", "cmp"), required=True)
    parser.add_argument("--reference", type=Path, required=True, help="JSON file written by `ref` mode")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    failures = 0

    def post(route, body):
        req = urllib.request.Request(base + route, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            return json.loads(response.read())

    def chat(prompt, extra, max_tokens=None):
        body = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens or args.max_tokens, "stream": False}
        body.update(extra)
        resp = post("/v1/chat/completions", body)
        choice = resp["choices"][0]
        return choice["message"], choice.get("finish_reason"), resp["usage"]["completion_tokens"]

    def ntok(text):
        return len(post("/tokenize", {"content": text})["tokens"])

    if args.mode == "ref":
        out = []
        for prompt in PROMPTS:
            for name, setting in SETTINGS:
                message, finish, n = chat(prompt, setting)
                out.append({"prompt": prompt, "setting": name, "message": message, "finish": finish, "tokens": n})
        args.reference.parent.mkdir(parents=True, exist_ok=True)
        args.reference.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("stored %d reference outputs in %s" % (len(out), args.reference))
        return

    if not args.reference.is_file():
        parser.error("reference file not found: %s" % args.reference)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    names = [name for name, _ in SETTINGS]
    stat = {}
    for ref in reference:
        setting = SETTINGS[names.index(ref["setting"])][1]
        message, finish, n = chat(ref["prompt"], setting)
        a = json.dumps(ref["message"], ensure_ascii=False, sort_keys=True)
        b = json.dumps(message, ensure_ascii=False, sort_keys=True)
        if a == b:
            verdict = "identical"
        else:
            i = 0
            while i < min(len(a), len(b)) and a[i] == b[i]:
                i += 1
            verdict = "differs from token %d of %d" % (ntok(a[:i]), ref["tokens"])
            failures += 1
        stat.setdefault(ref["setting"], [0, 0])
        stat[ref["setting"]][0 if a == b else 1] += 1
        print("  [%s] %d tokens, finish=%s, %s" % (ref["setting"], n, finish, verdict))
    for name, (same, diff) in stat.items():
        print("%s: %d identical, %d different" % (name, same, diff))

    a = chat(PROMPTS[1], SETTINGS[2][1])[0]
    b = chat(PROMPTS[1], SETTINGS[2][1])[0]
    repeat = a == b
    failures += 0 if repeat else 1
    print("temperature sampling, same seed twice: %s" % ("identical" if repeat else "DIFFERENT"))

    try:
        body = {"model": args.model, "messages": [{"role": "user", "content": "用一句话介绍北京"}], "max_tokens": 20,
                "temperature": 0, "logprobs": True, "top_logprobs": 5}
        resp = post("/v1/chat/completions", body)
        lp = resp["choices"][0].get("logprobs", {}).get("content") or []
        print("logprobs: %d positions, %d candidates at the first one" % (
            len(lp), len(lp[0].get("top_logprobs", [])) if lp else 0))
        failures += 0 if lp else 1
    except Exception as exc:
        print("logprobs: failed %r" % (exc,))
        failures += 1

    try:
        schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                  "required": ["name", "age"]}
        # thinking is disabled for this probe: with the default template the reasoning may use up the
        # token budget and leave the content empty
        body = {"model": args.model, "messages": [{"role": "user", "content": "生成一个虚构人物的姓名和年龄。"}],
                "max_tokens": 600, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "person", "schema": schema}}}
        resp = post("/v1/chat/completions", body)
        got = json.loads(resp["choices"][0]["message"].get("content") or "")
        print("json_schema: valid JSON, keys %s" % sorted(got.keys()))
        failures += 0 if sorted(got.keys()) == ["age", "name"] else 1
    except Exception as exc:
        print("json_schema: failed %r" % (exc,))
        failures += 1

    if failures:
        print("%d check(s) failed" % failures)
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
