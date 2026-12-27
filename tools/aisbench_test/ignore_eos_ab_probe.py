import json
import sqlite3
import sys
import time
import urllib.request


input_path = sys.argv[1]
ignore_eos = sys.argv[2].lower() == "true"
dp_rank = sys.argv[3] if len(sys.argv) > 3 else "0"

prompt = None
if input_path.endswith(".jsonl"):
    with open(input_path, encoding="utf-8") as f:
        row = json.loads(f.readline())
    value = row.get("messages") or row.get("question") or row.get("prompt") or row.get("input")
    prompt = value if isinstance(value, list) else [{"role": "user", "content": str(value)}]
else:
    con = sqlite3.connect(input_path)
    for (table,) in con.execute("select name from sqlite_master where type='table'"):
        cols = [r[1] for r in con.execute(f'pragma table_info("{table}")')]
        for col in ("prompt", "input", "messages"):
            if col not in cols:
                continue
            row = con.execute(
                f'select "{col}" from "{table}" where "{col}" is not null limit 1'
            ).fetchone()
            if not row:
                continue
            value = row[0]
            try:
                value = json.loads(value)
            except Exception:
                pass
            prompt = value if isinstance(value, list) else [{"role": "user", "content": str(value)}]
            break
        if prompt is not None:
            break
if prompt is None:
    raise RuntimeError("No prompt found")

body = {
    "model": "kimi-k3-dspark",
    "messages": prompt,
    "stream": True,
    "stream_options": {"include_usage": True},
    "max_tokens": 1024,
    "temperature": 0,
    "seed": 0,
    "ignore_eos": ignore_eos,
}
req = urllib.request.Request(
    "http://127.0.0.1:8088/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json", "X-data-parallel-rank": dp_rank},
)
events = []
content = []
reasoning = []
start = time.perf_counter()
with urllib.request.urlopen(req, timeout=1800) as resp:
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        obj = json.loads(line[6:])
        choices = obj.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        delta = choice.get("delta") or {}
        c = delta.get("content") or ""
        r = delta.get("reasoning_content") or delta.get("reasoning") or ""
        content.append(c)
        reasoning.append(r)
        events.append(
            {
                "t": time.perf_counter() - start,
                "content_len": len(c),
                "reasoning_len": len(r),
                "finish_reason": choice.get("finish_reason"),
            }
        )

print(json.dumps({
    "ignore_eos": ignore_eos,
    "dp_rank": dp_rank,
    "elapsed": time.perf_counter() - start,
    "events": len(events),
    "finish_reason": events[-1]["finish_reason"] if events else None,
    "content": "".join(content),
    "reasoning": "".join(reasoning),
    "tail_events": events[-10:],
}, ensure_ascii=False, indent=2))

