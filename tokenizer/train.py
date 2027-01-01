"""Train the project's byte-level BPE tokenizer."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers

from data.output_paths import require_new_output

SPECIAL = ["<|system|>", "<|user|>", "<|assistant|>", "<|revision|>",
           "<|check|>", "<|eos|>", "<|pad|>"]


def documents(files):
    """Yield whole documents so BPE can learn newline merges."""
    for path in map(Path, files):
        with path.open(encoding="utf-8") as stream:
            if path.name.endswith(".jsonl"):
                for line in stream:
                    yield json.loads(line)["text"] + "\n"
            else:
                yield from stream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--out", default="tokenizer/tokenizer.json")
    args = parser.parse_args()
    require_new_output(args.out)
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=65536, special_tokens=SPECIAL + ["<|unk|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tokenizer.train_from_iterator(documents(args.files), trainer)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out)


if __name__ == "__main__":
    main()
