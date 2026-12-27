"""Read completed AISBench results without changing raw logs or accessing a device."""
import argparse
import ast
import csv
import io
import json
import re
import sqlite3
from pathlib import Path
import numpy as np

def generated_settings(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rates, bursts = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "request_rate":
            rates.append(float(ast.literal_eval(node.value)))
        if isinstance(node, ast.keyword) and node.arg == "burstiness":
            bursts.append(float(ast.literal_eval(node.value)))
    if len(rates) != 1 or len(bursts) > 1:
        raise ValueError("Expected one generated model config and at most one burstiness")
    return rates[0], bursts[0] if bursts else 1.0

def stats(values):
    return {"mean": float(np.mean(values)), "p90": float(np.percentile(values, 90))}

def summarize(case):
    rr, burst = generated_settings(case / "temp_api.py")
    matches = list((case / "outputs").rglob("*_details.jsonl"))
    if len(matches) != 1:
        raise ValueError("Select one completed case directory containing exactly one details JSONL")
    detail = matches[0]
    rows = [json.loads(line) for line in detail.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("No requests")
    failures = [r for r in rows if not r.get("success")]
    if failures:
        raise ValueError(f"{len(failures)} failed requests; inspect raw output")
    requests = []
    for row in rows:
        points = row["time_points"]
        if isinstance(points, dict):
            db_name = Path(row["db_name"]).name
            candidates = list(detail.parent.rglob(db_name))
            if len(candidates) != 1:
                raise ValueError("Ambiguous or missing time-point database")
            with sqlite3.connect(candidates[0].resolve().as_uri() + "?mode=ro", uri=True) as con:
                result = con.execute("SELECT arr_blob FROM numpy_store WHERE id=?", (points["__db_ref__"],)).fetchone()
            if result is None:
                raise ValueError("Missing time-point record")
            times = np.load(io.BytesIO(result[0]), allow_pickle=False)
        else:
            times = np.asarray(points, dtype=float)
        if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
            raise ValueError("Invalid timestamps")
        output = int(row["output_tokens"])
        requests.append({
            "id": row["id"], "input_tokens": int(row["input_tokens"]), "output_tokens": output,
            "start_s": float(times[0]), "first_token_s": float(times[1]), "end_s": float(times[-1]),
            "ttft_ms": float((times[1] - times[0]) * 1000),
            "e2e_ms": float((times[-1] - times[0]) * 1000),
            "tpot_ms": float((times[-1] - times[1]) * 1000 / (output - 1)) if output > 1 else None,
        })
    durations = {r["output_tokens"] for r in requests}
    if len(durations) != 1:
        raise ValueError("Do not combine cases with different output lengths")
    for i, row in enumerate(requests):
        begin = row["first_token_s"] if row["output_tokens"] > 1 else row["start_s"]
        row["overlapped"] = any(max(begin, other["start_s"]) < min(row["end_s"], other["end_s"])
                                for j, other in enumerate(requests) if i != j)
    summary_jsons = [p for p in detail.parent.glob("*.json") if p.name == detail.name.replace("_details.jsonl", ".json")]
    if len(summary_jsons) != 1:
        raise ValueError("Missing AISBench performance JSON")
    perf = json.loads(summary_jsons[0].read_bytes())
    if perf["Success Requests"]["total"] != len(requests) or perf["Failed Requests"]["total"] != 0:
        raise ValueError("Performance summary and details disagree")
    def scalar(name):
        return perf[name]["total"]
    with (case / "aisbench_result.csv").open(encoding="utf-8-sig") as stream:
        legacy = list(csv.DictReader(stream))
    if len(legacy) != 1:
        raise ValueError("Select one case, not appended multi-run CSV")
    gaps = np.diff(sorted(r["start_s"] for r in requests))
    out = {
        "requests": len(requests), "success": len(requests), "fail": 0,
        "rr": rr, "burstiness": burst, "legacy_csv_rr": float(legacy[0]["rr"]),
        "qps": float(str(scalar("Request Throughput")).split()[0]),
        "average_concurrency": float(scalar("Concurrency")),
        "concurrency_limit": int(scalar("Max Concurrency")),
        "benchmark_duration_ms": float(str(scalar("Benchmark Duration")).split()[0]),
        "ttft_ms": stats([r["ttft_ms"] for r in requests]),
        "e2e_ms": stats([r["e2e_ms"] for r in requests]),
        "tpot_ms": stats([r["tpot_ms"] for r in requests]) if all(r["tpot_ms"] is not None for r in requests) else None,
        "overlap_requests": sum(r["overlapped"] for r in requests), "rows": requests,
        "arrival_gap_s": stats(gaps) if len(gaps) else None,
    }
    before, after = case / "before.prom", case / "after.prom"
    if before.exists() and after.exists():
        def counter(path, key):
            return sum(float(line.split()[-1]) for line in path.read_text().splitlines()
                       if line.startswith((key + "{", key + " ")))
        queries = counter(after, "vllm:prefix_cache_queries_total") - counter(before, "vllm:prefix_cache_queries_total")
        hits = counter(after, "vllm:prefix_cache_hits_total") - counter(before, "vllm:prefix_cache_hits_total")
        if queries < 0 or hits < 0:
            raise ValueError("Counters reset during the measurement")
        out["prefix_cache"] = {"queries": queries, "hits": hits, "hit_fraction": hits / queries if queries else None}
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize(args.case.resolve())
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")

if __name__ == "__main__":
    main()
