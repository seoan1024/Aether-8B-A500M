"""Prepare filtered text from a Hugging Face dataset as JSONL."""
import argparse
import json

from datasets import load_dataset

from data.filtering import filter_record, deduplicate
from data.output_paths import atomic_text_output, require_new_output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True,
                        help="HF dataset ID recorded in data/sources.yaml")
    parser.add_argument("--config")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--out", default="work/pretrain.jsonl")
    args = parser.parse_args()
    if args.split != "train":
        parser.error("pretraining preparation requires the train split")
    require_new_output(args.out)
    dataset = load_dataset(args.dataset, args.config, split=args.split, trust_remote_code=False)
    rows = (record for raw in dataset
            if (record := filter_record(raw, args.text_key)) is not None)
    with atomic_text_output(args.out) as stream:
        for record in deduplicate(rows):
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}; record token counts after tokenizer packing in training logs")


if __name__ == "__main__":
    main()
