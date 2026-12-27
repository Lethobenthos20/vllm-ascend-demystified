"""Offline byte checks for this published client snapshot."""
import hashlib
import json
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent
    record = json.loads((root / "provenance.json").read_bytes())
    bad = []
    for name, expected in record["published_sha256"].items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            bad.append(name)
    if bad:
        raise SystemExit("Missing or changed snapshot files: " + ", ".join(bad))
    print("Verified published client files:", len(record["published_sha256"]))
    print("This is an offline check. No service or device was accessed.")

if __name__ == "__main__":
    main()
