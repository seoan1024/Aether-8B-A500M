"""Merge normalized SFT JSONL sources and remove exact duplicate conversations."""
import argparse
import hashlib
import json

from data.output_paths import ensure_separate_output, atomic_text_output


def combine(inputs, output):
    ensure_separate_output(output, *inputs)
    seen = set()
    count = dropped = 0
    with atomic_text_output(output) as out:
        for path in inputs:
            with open(path, encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    content = row.get("messages") or {
                        k: row[k] for k in ("prompt", "completion", "draft", "revision", "protocol",
                                            "verification_targets", "verification_only") if k in row
                    }
                    key = hashlib.sha256(json.dumps({"messages": content,
                                                     "verification_label": row.get("verification_label")},
                                                    ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                    if key in seen:
                        dropped += 1
                        continue
                    seen.add(key)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
    return dict(output=str(output), unique_examples=count, exact_duplicates_removed=dropped)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", default="work/sft.jsonl")
    args = parser.parse_args()
    print(json.dumps(combine(args.inputs, args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
