"""Sample train-only English and Korean text before tokenizer training."""
import argparse
import json

from datasets import load_dataset
from huggingface_hub import HfApi
from tqdm import tqdm

from data.filtering import filter_record
from data.output_paths import atomic_text_output, require_new_output

SOURCES = [("ko", "HuggingFaceFW/fineweb-2", "kor_Hang"),
           ("en", "HuggingFaceFW/fineweb", "default")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bytes-per-language", type=int, default=1_000_000_000)
    parser.add_argument("--out", default="work/tokenizer_corpus.jsonl")
    parser.add_argument("--seed", type=int, default=20261227)
    args = parser.parse_args()
    if args.bytes_per_language <= 0:
        parser.error("--bytes-per-language must be positive")
    require_new_output(args.out)
    report, revisions = {}, {}
    api = HfApi()
    with atomic_text_output(args.out) as stream:
        for lang, name, config in SOURCES:
            revisions[name] = api.dataset_info(name).sha
            dataset = load_dataset(name, config, split="train", streaming=True,
                                   revision=revisions[name], trust_remote_code=False)
            dataset = dataset.shuffle(seed=args.seed, buffer_size=10000)
            used = docs = 0
            with tqdm(total=args.bytes_per_language, desc=f"tokenizer sample {lang}",
                      unit="B", unit_scale=True) as bar:
                for row in dataset:
                    cleaned = filter_record(row)
                    if cleaned is None:
                        continue
                    text = cleaned["text"]
                    stream.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                    size = len(text.encode("utf-8"))
                    used += size
                    docs += 1
                    bar.update(size)
                    if used >= args.bytes_per_language:
                        break
            if used < args.bytes_per_language:
                raise RuntimeError(f"{lang} source exhausted after {used} bytes")
            report[lang] = {"bytes_approx": used, "documents": docs}
    print(json.dumps({"output": args.out, "seed": args.seed,
                      "dataset_revisions": revisions, "sampling": report},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
