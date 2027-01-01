"""Verification cases from public SFT rows whose answers can be checked by rule.

Each wrong answer is wrong by construction from the row itself: another multiple-choice
option, another NLI label, a changed final number, a translation whose numbers no longer
match the source, or a span that answers a different question about the same passage.
Open-ended chat and writing rows have no reference answer and are not used.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys

from data.verification_seed import self_check_rows

GROUPS = ("qasc", "nli", "gsm8k", "translation", "kosquad", "mrc")
NLI_LABELS = ("함의", "중립", "모순")
NO_ANSWER = {"kosquad": "주어진 문맥만으로는 답을 확인할 수 없습니다.",
             "mrc": "본문에 답을 뒷받침하는 정보가 없습니다."}
PASSAGE = {"kosquad": "문맥을 읽고 질문에 답하세요.\n문맥: ", "mrc": "본문에 근거해서 답하세요.\n"}
DELTAS = (-3, -2, -1, 1, 2, 3)
NUMBER = re.compile(r"\d+")


def two_wrong(rng, candidates):
    """Two distinct wrong answers in a reproducible order, or None."""
    pool = sorted(set(candidates))
    if len(pool) < 2:
        return None
    wrong, wrong2 = rng.sample(pool, 2)
    return wrong, wrong2


def qasc_wrong(rng, question, answer):
    _, marker, tail = question.rpartition("\n선택지: ")
    if not marker:
        return None
    options, label = [], "A"
    rest = tail
    if not rest.startswith("A. "):
        return None
    # Options are joined as "A. text; B. text"; labels are consecutive letters.
    while rest:
        following = f"; {chr(ord(label) + 1)}. "
        end = rest.find(following)
        options.append(rest if end < 0 else rest[:end])
        if end < 0:
            break
        rest = rest[end + 2:]
        label = chr(ord(label) + 1)
    choices = ["정답: " + option for option in options]
    if answer not in choices:
        return None
    return two_wrong(rng, [choice for choice in choices if choice != answer])


def nli_wrong(rng, answer):
    if answer not in NLI_LABELS:
        return None
    return two_wrong(rng, [label for label in NLI_LABELS if label != answer])


def shift_number(value, delta):
    number = int(value) + delta
    if number < 0:
        return None
    text = str(number)
    # Keep zero-padded fields such as "07" the same width.
    return text.zfill(len(value)) if value.startswith("0") else text


def gsm8k_wrong(rng, answer):
    match = re.search(r"Answer: (-?[\d,]*\d)\s*$", answer)
    if not match:
        return None
    raw = match[1]
    value = int(raw.replace(",", ""))
    def render(number):
        return f"{number:,}" if "," in raw else str(number)
    candidates = [answer[:match.start(1)] + render(value + delta) + answer[match.end(1):] for delta in DELTAS]
    return two_wrong(rng, candidates)


def translation_wrong(rng, answer):
    # The normalizer only keeps pairs whose numbers match, so a changed number is a mistranslation.
    matches = list(NUMBER.finditer(answer))
    if not matches:
        return None
    reference = sorted(NUMBER.findall(answer))
    candidates = []
    for match in matches:
        for delta in DELTAS:
            changed = shift_number(match[0], delta)
            if changed is None:
                continue
            text = answer[:match.start()] + changed + answer[match.end():]
            if sorted(NUMBER.findall(text)) != reference:
                candidates.append(text)
    return two_wrong(rng, candidates)


def passage_parts(group, question):
    body, marker, _ = question.rpartition("\n질문: ")
    prefix = PASSAGE[group]
    if not marker or not body.startswith(prefix):
        return None
    return body[len(prefix):]


def overlaps(a, b):
    a, b = a.strip().casefold(), b.strip().casefold()
    return not a or not b or a in b or b in a


def passage_wrong(rng, group, answer, siblings):
    """Answers to other questions about the same passage, plus the no-answer reply."""
    candidates = [other for other in siblings if not overlaps(other, answer)]
    if answer != NO_ANSWER[group]:
        candidates.append(NO_ANSWER[group])
    return two_wrong(rng, candidates)


def load(path, group):
    rows = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split", "train") != "train":
                raise ValueError(f"{path}: refusing held-out rows")
            messages = row.get("messages") or []
            if (row.get("group") != group or len(messages) != 2
                    or [m.get("role") for m in messages] != ["user", "assistant"]):
                continue
            rows.append(row)
    return rows


def cases(group, rows, rng):
    siblings = defaultdict(list)
    if group in PASSAGE:
        for row in rows:
            context = passage_parts(group, row["messages"][0]["content"])
            answer = row["messages"][1]["content"]
            if context is not None and answer != NO_ANSWER[group]:
                siblings[context].append(answer)
    for row in rows:
        question, answer = (m["content"] for m in row["messages"])
        if group == "qasc":
            wrong = qasc_wrong(rng, question, answer)
        elif group == "nli":
            wrong = nli_wrong(rng, answer)
        elif group == "gsm8k":
            wrong = gsm8k_wrong(rng, answer)
        elif group == "translation":
            wrong = translation_wrong(rng, answer)
        else:
            context = passage_parts(group, question)
            wrong = None if context is None else passage_wrong(rng, group, answer, siblings[context])
        if wrong:
            yield row, dict(q=question, final=answer, wrong=wrong[0], wrong2=wrong[1])


def fits(case, tok, limit):
    """The longest generated row: prompt, two answers, two checks, revision and EOS."""
    if tok is None:
        return True
    prompt = len(tok.encode(f"<|user|>\n{case['q']}\n<|assistant|>\n").ids)
    longest = max(len(tok.encode(case[key]).ids) for key in ("final", "wrong", "wrong2"))
    return prompt + 2 * longest + 4 <= limit


def general_review(inputs, tok=None, limit=2048, per_group=2000, seed=42):
    by_group = defaultdict(list)
    for path in inputs:
        with open(path, encoding="utf-8") as stream:
            first = stream.readline()
        if not first:
            continue
        group = json.loads(first).get("group")
        if group in GROUPS:
            by_group[group].extend(load(path, group))
    counts, parsed = Counter(), Counter()
    for index, group in enumerate(GROUPS):
        rows = by_group.get(group, [])
        rng = random.Random(seed + index)
        rng.shuffle(rows)
        for row, case in cases(group, rows, rng):
            if counts[group] >= per_group:
                break
            parsed[group] += 1
            if not fits(case, tok, limit):
                continue
            counts[group] += 1
            for item in self_check_rows(case, row.get("source", group)):
                item.update(group="general_review", origin_group=group, split="train",
                            license=row.get("license"), config=row.get("config"),
                            source_row=row.get("source_row"),
                            source_revision=row.get("revision"))
                yield item
    # Rows that cannot be parsed indicate a format change; long rows only depend on --seq-len.
    unparsed = [group for group in GROUPS if by_group.get(group) and not parsed[group]]
    if unparsed:
        raise ValueError(f"no rule-based verification cases could be built for {unparsed}")
    too_long = [group for group in GROUPS if parsed[group] and not counts[group]]
    if too_long:
        print(f"warning: every verification case exceeds --seq-len {limit} for {too_long}", file=sys.stderr)
    if not counts:
        raise ValueError("no verification cases fit; supply normalized SFT sources or a longer --seq-len")


def main():
    from data.output_paths import require_new_output, atomic_text_output, ensure_separate_output
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True, help="normalized sft-<group>.jsonl files")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokenizer")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--per-group", type=int, default=2000, help="cases per source group; each makes six rows")
    a = p.parse_args()
    if a.per_group < 1:
        p.error("--per-group must be positive")
    require_new_output(a.out)
    ensure_separate_output(a.out, *a.inputs)
    tok = None
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
    cases_by_group = Counter()
    with atomic_text_output(a.out) as stream:
        for row in general_review(a.inputs, tok, a.seq_len, a.per_group):
            cases_by_group[row["origin_group"]] += row["verification_targets"] == [1]
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print({"cases": dict(cases_by_group), "rows_per_case": 6})


if __name__ == "__main__":
    main()
