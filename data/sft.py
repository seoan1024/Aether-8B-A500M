"""Normalize public train splits from the project source ledger."""
import argparse
import ast
import json
import os
from pathlib import Path
import random
import re

from datasets import load_dataset
from huggingface_hub import HfApi
from tqdm import tqdm
import yaml
from data.output_paths import require_new_output


def public_sources():
    ledger = Path(__file__).with_name("sources.yaml")
    return {item["group"]: item for item in yaml.safe_load(ledger.read_text(encoding="utf-8"))["sft"]
            if "url" in item}


def pair(question, answer):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def normalize(name, row):
    if name == "databricks/databricks-dolly-15k":
        user = row["instruction"]
        if row.get("context"):
            user += "\n\nContext:\n" + row["context"]
        return pair(user, row["response"])
    if name == "KETI-NLP/kor_squad_v2":
        answers = row["answers"]["text"]
        answer = answers[0] if answers else "주어진 문맥만으로는 답을 확인할 수 없습니다."
        return pair(f"문맥을 읽고 질문에 답하세요.\n문맥: {row['context']}\n질문: {row['question']}", answer)
    if name == "KETI-NLP/kor_qasc":
        choices = row["choices"]
        options = {k: f"{k}. {v}" for k, v in zip(choices["label"], choices["text"], strict=True)}
        user = (f"질문: {row['question']}\n근거 1: {row['fact1']}\n근거 2: {row['fact2']}\n선택지: "
                + "; ".join(options.values()))
        key = row["answerKey"]
        return pair(user, f"정답: {options[key]}" if key in options else "")
    raise ValueError(f"dataset not in locked SFT allowlist: {name}")


def submissions(row):
    """Select a representative accepted solution. Parse Python only; never execute submissions."""
    solutions = row["solutions"]
    if isinstance(solutions, dict):
        candidates = zip(solutions["language"], solutions["solution"])
    else:
        candidates = ((item["language"], item["solution"]) for item in solutions)
    selected_by_language = {}
    for lang, code in candidates:
        if lang not in (2, 3) or not code or not 24 <= len(code) <= 4500:
            continue
        if lang == 3:
            try:
                ast.parse(code)
            except (ValueError, SyntaxError, RecursionError):
                continue
        selected_by_language.setdefault(lang, []).append(code.strip())
    delimiter = chr(96) * 3
    for lang, pool in sorted(selected_by_language.items()):
        median_length = sorted(map(len, pool))[(len(pool) - 1) // 2]
        code = min(pool, key=lambda item: (abs(len(item) - median_length), len(item), item))
        label, fence = ("Python 3", "python") if lang == 3 else ("C++", "cpp")
        yield pair(f"Solve this problem in {label}. Read stdin and write stdout.\n{row['description']}",
                   f"{delimiter}{fence}\n{code}\n{delimiter}")


def examples(group, row, index):
    if group == "korean_general":
        instruction, context, output = (str(row.get(k) or "").strip() for k in ("instruction", "input", "output"))
        if instruction and re.search(r"[가-힣]", instruction) and re.search(r"[가-힣]", output):
            yield pair(instruction + ("\n\n" + context if context else ""), output)
    elif group == "korean_writing":
        turns = row.get("conversations") or []
        if isinstance(turns, list) and len(turns) == 2 and all(isinstance(t, dict) for t in turns):
            if turns[0].get("from") == "human" and turns[1].get("from") == "gpt":
                yield pair(turns[0].get("value") or "", turns[1].get("value") or "")
    elif group in ("dolly", "kosquad", "qasc"):
        yield normalize(LEGACY[group], row)
    elif group == "chat":
        yield pair(row["Q"], row["A"])
    elif group == "dialogue":
        turns = row["dialogue"]
        if isinstance(turns, dict):
            turns = [dict(role=r, text=t) for r, t in zip(turns["role"], turns["text"], strict=True)]
        messages = [{"role": "system", "content": "가상의 안내 상황을 연습합니다. 실제 예약이나 결제는 진행하지 않습니다."}]
        for i, turn in enumerate(turns):
            if turn["role"] != ("sys" if i % 2 else "user"):
                return
            messages.append({"role": "assistant" if i % 2 else "user", "content": turn["text"]})
        if len(messages) > 2:
            yield messages if messages[-1]["role"] == "assistant" else messages[:-1]
    elif group == "nli":
        labels = ("함의", "중립", "모순")
        if row["label"] in range(3):
            yield pair(f"전제와 가설의 관계를 함의, 중립, 모순 중 하나로 판정하세요.\n전제: {row['premise']}\n가설: {row['hypothesis']}",
                       labels[row["label"]])
    elif group == "mrc":
        if index % 4 == 0 and row.get("title", "").strip():
            yield pair("다음 글의 핵심을 담은 제목을 한 줄로 쓰세요.\n" + row["context"], row["title"])
        else:
            answers = row["answers"]
            texts = answers["text"] if isinstance(answers, dict) else [a["text"] for a in answers]
            if row["is_impossible"] or texts:
                answer = "본문에 답을 뒷받침하는 정보가 없습니다." if row["is_impossible"] else texts[0]
                yield pair(f"본문에 근거해서 답하세요.\n{row['context']}\n질문: {row['question']}", answer)
    elif group == "translation":
        ko, en = row["ko"].strip(), row["en"].strip()
        if not (re.search("[가-힣]", ko) and re.search("[A-Za-z]", en) and 0.22 < len(ko) / len(en) < 2):
            return
        if sorted(re.findall(r"\d+", ko)) != sorted(re.findall(r"\d+", en)):
            return
        yield pair("영어로 옮겨 주세요.\n" + ko, en) if index % 2 else pair("한국어로 번역해 주세요.\n" + en, ko)
    elif group == "gsm8k":
        answer = re.sub(r"<<[^<>]*>>", "", row["answer"]).replace("#### ", "Answer: ")
        yield pair(row["question"], answer)
    elif group == "programs":
        yield from submissions(row)
    else:
        raise ValueError(f"unsupported task {group}")


SOURCES = public_sources()
LEGACY = {group: SOURCES[group]["name"] for group in ("dolly", "kosquad", "qasc")}


def collect(group, path, api, revisions=None):
    require_new_output(path, str(path) + ".manifest.json")
    spec = SOURCES[group]
    name = spec["name"]
    if revisions is None:
        revisions = {}
    if name not in revisions:
        revisions[name] = api.dataset_info(name).sha
    revision = revisions[name]
    ds = load_dataset(name, spec.get("config"), split="train", revision=revision, streaming=True)
    if group == "programs":
        ds = ds.select_columns(["name", "description", "solutions"])
    # Retain a uniform candidate pool for large sources before tokenization.
    limit = {"kosquad": 28000, "translation": 16000}.get(group)
    pool, rng = [], random.Random(42)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path) + ".tmp")
    valid = 0
    try:
        with temp.open("w", encoding="utf-8") as out:
            for i, row in enumerate(tqdm(ds, desc=group)):
                for messages in examples(group, row, i):
                    if not all(m["content"] and m["content"].strip() and "<|" not in m["content"] for m in messages):
                        continue
                    entry = dict(source=name, group=group, messages=messages, source_row=i, revision=revision,
                                 split="train", license=spec["license"], config=spec.get("config"))
                    if group == "programs":
                        entry["problem"] = row["name"]
                    line = json.dumps(entry, ensure_ascii=False) + "\n"
                    valid += 1
                    if not limit:
                        out.write(line)
                    elif len(pool) < limit:
                        pool.append(line)
                    else:
                        j = rng.randrange(valid)
                        if j < limit:
                            pool[j] = line
            out.writelines(pool)
        if not valid:
            raise ValueError(f"no usable training rows for {group}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    manifest = dict(dataset=name, config=spec.get("config"), split="train", license=spec["license"],
                    revision=revision, candidates=valid, examples=len(pool) or valid)
    Path(str(path) + ".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--dataset", choices=list(LEGACY.values()))
    choice.add_argument("--group", choices=list(SOURCES))
    choice.add_argument("--all", action="store_true", help="write all public sources to the output directory")
    p.add_argument("--split", choices=["train"], default="train")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    api = HfApi()
    if a.all:
        require_new_output(*(p for group in SOURCES for p in
                             (a.out / f"sft-{group}.jsonl", a.out / f"sft-{group}.jsonl.manifest.json")))
        revisions = {}
        for group in SOURCES:
            collect(group, a.out / f"sft-{group}.jsonl", api, revisions)
    else:
        group = a.group or next(g for g, name in LEGACY.items() if name == a.dataset)
        collect(group, a.out, api)


if __name__ == "__main__":
    main()
