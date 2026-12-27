#!/usr/bin/env python3
"""Speed probe for the tuned Qwen4 server. Usage: python3 probe.py LABEL [REPS] [MAXTOK]"""
import json, os, sys, time, urllib.request

BASE = os.environ.get("BASE", "http://127.0.0.1:8091")
PROMPTS = [
    "Write a Python function that merges overlapping intervals, with docstrings and examples.",
    "Explain how a hash table resolves collisions using open addressing, with a short code example in Python.",
    "Write a JavaScript debounce function with a cancel method, JSDoc and two usage examples.",
]
TEMP = float(os.environ.get("PROBE_TEMP", "0.6"))

def chat(content, max_tokens=320, temp=TEMP, timeout=900):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": temp, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 0.0, "repeat_penalty": 1.0,
            "chat_template_kwargs": {"reasoning_effort": "low"}, "cache_prompt": False}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    tm = d.get("timings") or {}
    msg = d["choices"][0]["message"]
    return {"wall_s": round(time.time() - t0, 2), "prompt_n": tm.get("prompt_n"),
            "prefill_tps": round(tm.get("prompt_per_second", 0), 1), "predicted_n": tm.get("predicted_n"),
            "decode_tps": round(tm.get("predicted_per_second", 0), 1),
            "draft_n": tm.get("draft_n"),
            "draft_acc": round(tm["draft_n_accepted"] / tm["draft_n"], 3) if tm.get("draft_n") else None,
            "reasoning_chars": len(msg.get("reasoning_content") or ""),
            "content_chars": len(msg.get("content") or ""), "finish": d["choices"][0].get("finish_reason")}

if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 320
    for p in PROMPTS[:2]:
        chat(p, max_tokens=64)
    out = []
    for i, p in enumerate(PROMPTS[:reps]):
        r = chat(p, max_tokens=max_tokens)
        r.update({"label": label, "i": i, "temp": TEMP, "max_tokens": max_tokens})
        out.append(r)
        print(json.dumps(r), flush=True)
    avg = sum(r["decode_tps"] for r in out) / len(out)
    acc = [r["draft_acc"] for r in out if r["draft_acc"] is not None]
    rec = {"label": label, "avg_decode_tps": round(avg, 1),
           "avg_draft_acc": round(sum(acc) / len(acc), 3) if acc else None, "rows": out}
    print("SUMMARY " + json.dumps({k: rec[k] for k in ("label", "avg_decode_tps", "avg_draft_acc")}))
    with open(os.environ.get("PROBES_OUT", "probes.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
