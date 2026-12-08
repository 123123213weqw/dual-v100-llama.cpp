#!/usr/bin/env python3
"""Decode benchmark for structured output at temperature 0 against a running llama.cpp server.

Five synthetic tasks (three JSON generation tasks, one JSON-schema extraction, one tool-call
list) are sent to /v1/chat/completions. Every task records the decode rate, the tokens per
verification step, whether the output parses as JSON and a hash of the output text, so the
outputs of two server configurations can be compared. The prompts contain only the synthetic
data generated here.

The script never starts a server. It appends one JSON line per task to
<output-dir>/jsonbench-<label>.jsonl and stores each output in
<output-dir>/jsonbench-out-<label>-<task>.txt.
"""

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

TASKS = ("json-tpl", "json-csv", "json-gen", "json-schema", "tool-calls")


def tickets():
    cat = ["billing", "login", "shipping", "mobile app", "api", "account", "data sync"]
    pri = ["low", "normal", "high", "urgent"]
    rows = []
    for i in range(1, 21):
        rows.append(
            "Ticket #%d (%d-0%d-%02d, %s, %s): customer reported issue number %d, handled by agent %d, "
            "closed after %d minutes." % (i, 2020 + i % 7, 1 + i % 9, 1 + (i * 7) % 28, cat[i % 7], pri[i % 4],
                                          1000 + i * 37, 10 + i % 23, 5 + (i * 13) % 400))
    return "\n".join(rows)


def csv_rows():
    cust = ["Acme Corp", "Blue Harbor", "Cedar Lane Ltd", "Dover Systems", "Eastwind Trading"]
    prod = ["USB-C dock", "27 inch monitor", "mechanical keyboard", "noise-cancelling headset", "4K webcam",
            "laptop stand"]
    city = ["Hangzhou", "Suzhou", "Ningbo", "Wenzhou", "Shaoxing", "Jiaxing"]
    st = ["paid", "shipped", "pending", "refunded"]
    rows = ["order_id,customer,product,qty,unit_price,city,status"]
    for i in range(30):
        rows.append("%d,%s,%s,%d,%.2f,%s,%s" % (5001 + i, cust[i % 5], prod[i % 6], i % 7 + 1, 19.5 + i * 2.25,
                                                city[i % 6], st[i % 4]))
    return "\n".join(rows)


SCHEMA_TICKETS = {
    "type": "object",
    "properties": {
        "tickets": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"}, "date": {"type": "string"}, "category": {"type": "string"},
                    "priority": {"type": "string"}, "summary": {"type": "string"}},
                "required": ["id", "date", "category", "priority", "summary"], "additionalProperties": False}}},
    "required": ["tickets"], "additionalProperties": False}

PROMPTS = {
    "json-tpl": (
        "Output a JSON array of 30 REST endpoint objects. Field order must be exactly: id, method, path, "
        "controller, action, auth, rate_limit, timeout_ms. id runs from 1 to 30. method cycles through GET, "
        "POST, PUT, DELETE. path has the form /api/v1/resources/{id}. controller has the form "
        "Resource{id}Controller. action has the form handle{id}. auth is always \"token\". rate_limit is "
        "always 100. timeout_ms is always 30000. Output only the JSON array.", {}),
    "json-csv": (
        "Convert the CSV below into a JSON array of objects with keys order_id, customer, product, qty, "
        "unit_price, city, status, in that order. Keep every value exactly as in the CSV (order_id and qty as "
        "integers, unit_price as a number). Output only the JSON array.\n\n" + csv_rows(), {}),
    "json-gen": (
        "Generate a JSON array of 25 employee records. Each record has the fields id, name, email, department, "
        "salary, skills (array of 3 strings), remote (boolean), hired (date string). Use realistic and varied "
        "values. Output only the JSON array.", {}),
    "json-schema": (
        "Extract every support ticket from the text below. Output one object per ticket inside the tickets "
        "array.\n\n" + tickets(),
        {"response_format": {"type": "json_schema", "json_schema": {"name": "tickets", "schema": SCHEMA_TICKETS}}}),
    "tool-calls": (
        "Output a JSON array of 40 tool-call objects for order ids 1001 to 1040. Each element must have exactly "
        "this shape: {\"name\":\"get_order_status\",\"arguments\":{\"order_id\":<id>,\"include_items\":true}}. "
        "Output only the JSON array.", {}),
}


def valid_json(out):
    text = out.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    try:
        json.loads(text)
        return True
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:9931")
    parser.add_argument("--model", default="qwen4-35b-a3b", help="model alias served by the server")
    parser.add_argument("--label", required=True, help="server configuration label used in the file names")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--tasks", default=",".join(TASKS), help="comma-separated subset of %s" % ", ".join(TASKS))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--output-dir", type=Path, default=Path("results/raw/qwen4-a3b"))
    args = parser.parse_args()
    only = set(args.tasks.split(",")) if args.tasks else set(TASKS)
    unknown = only - set(TASKS)
    if unknown or args.max_tokens <= 0:
        parser.error("unknown tasks: %s" % ", ".join(sorted(unknown)) if unknown else "--max-tokens must be positive")

    url = args.url.rstrip("/") + "/v1/chat/completions"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record = args.output_dir / ("jsonbench-%s.jsonl" % args.label)
    print("== %s: %s, model %s, up to %d tokens per task, temperature %g ==" % (
        args.label, url, args.model, args.max_tokens, args.temperature), flush=True)

    rates = []
    with record.open("a", encoding="utf-8") as sink:
        for name, (prompt, extra) in PROMPTS.items():
            if name not in only:
                continue
            body = {"model": args.model, "stream": False, "max_tokens": args.max_tokens,
                    "temperature": args.temperature, "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": prompt}]}
            body.update(extra)
            t0 = time.time()
            try:
                req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                resp = json.loads(urllib.request.urlopen(req, timeout=args.timeout).read())
            except urllib.error.HTTPError as exc:
                print("%-11s HTTP %d %s" % (name, exc.code, exc.read()[:200].decode("utf-8", "replace")), flush=True)
                continue
            except Exception as exc:
                print("%-11s request failed %r" % (name, exc), flush=True)
                continue
            if "error" in resp:
                print("%-11s server error %s" % (name, str(resp["error"])[:200]), flush=True)
                continue
            tm = resp.get("timings", {})
            choice = resp["choices"][0]
            out = choice["message"].get("content") or ""
            n = tm.get("predicted_n") or 0
            dn = tm.get("draft_n") or 0
            dok = tm.get("draft_n_accepted") or 0
            steps = n - dok
            row = {"task": name, "n": n, "tps": tm.get("predicted_per_second"), "draft_n": dn, "draft_ok": dok,
                   "steps": steps, "al": (n / float(steps)) if steps > 0 else None,
                   "draft_ms": tm.get("draft_ms"), "predicted_ms": tm.get("predicted_ms"),
                   "prompt_n": tm.get("prompt_n"), "json": valid_json(out), "finish": choice.get("finish_reason"),
                   "sha": hashlib.sha256(out.encode()).hexdigest()[:12], "len": len(out), "wall": time.time() - t0}
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            (args.output_dir / ("jsonbench-out-%s-%s.txt" % (args.label, name))).write_text(out, encoding="utf-8")
            if row["tps"]:
                rates.append(row["tps"])
            print("%-11s %4d tokens @ %6.1f tok/s | %4.2f tok/step | draft %d accepted %d | JSON %s | %s | "
                  "sha %s | %.1fs" % (name, n, row["tps"] or 0, row["al"] or 0, dn, dok,
                                      "valid" if row["json"] else "invalid", row["finish"], row["sha"],
                                      row["wall"]), flush=True)
    if rates:
        print("mean %.1f tok/s (%d tasks)" % (sum(rates) / len(rates), len(rates)), flush=True)
    else:
        print("no valid results", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
