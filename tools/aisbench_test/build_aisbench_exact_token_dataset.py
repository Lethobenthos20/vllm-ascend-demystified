import argparse
import hashlib
import json
from pathlib import Path


EXPECTED_TOKEN_COUNT = 8192
EXPECTED_TOKEN_SHA256 = (
    "4825bf16ae78f7b19384d8e6a356195a91aed115a8ddca743d921aa93b60f26b"
)


def token_ids_sha256(token_ids):
    digest = hashlib.sha256()
    for token_id in token_ids:
        digest.update(str(token_id).encode("ascii"))
        digest.update(b",")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    rows = []
    with args.source.open(encoding="utf-8") as source_file:
        for line_number, line in enumerate(source_file, 1):
            source_row = json.loads(line)
            token_ids = source_row["prompt"]
            actual_hash = token_ids_sha256(token_ids)
            if len(token_ids) != EXPECTED_TOKEN_COUNT:
                raise ValueError(
                    f"row {line_number}: token count {len(token_ids)}"
                )
            if actual_hash != EXPECTED_TOKEN_SHA256:
                raise ValueError(
                    f"row {line_number}: token hash {actual_hash}"
                )
            rows.append(
                {
                    "question": json.dumps(token_ids, separators=(",", ":")),
                    "answer": "#### 0",
                }
            )

    if len(rows) != 4:
        raise ValueError(f"expected 4 rows, got {len(rows)}")

    with args.destination.open("w", encoding="utf-8") as destination_file:
        for row in rows:
            destination_file.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )

    print(
        json.dumps(
            {
                "rows": len(rows),
                "token_count_per_row": EXPECTED_TOKEN_COUNT,
                "token_ids_sha256": EXPECTED_TOKEN_SHA256,
                "destination": str(args.destination),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
