"""Deterministic, locally computed verification tasks with disjoint splits."""
import argparse
import json
import random
from pathlib import Path

from data.verification_seed import self_check_rows


def cases(count, seed=42, held_out=False):
    rng = random.Random(seed + (100003 if held_out else 0))
    seen = set()
    i = 0
    while i < count:
        # Separate numeric ranges prevent exact train/test question overlap.
        base = 1000 if held_out else 0
        a, b, c = base + rng.randint(12, 999), rng.randint(2, 12), rng.randint(2, 11)
        xs = [rng.randint(1, 30) + base for _ in range(5)]
        kind = i % 16
        tasks = [
            (f"{a} + {b}는 얼마인가요?", a+b),
            (f"{a}에서 {b}를 빼면 얼마인가요?", a-b),
            (f"{a} × {b}를 계산하세요.", a*b),
            (f"가로 {a}cm, 세로 {b}cm인 직사각형의 넓이는 몇 cm²인가요?", a*b),
            (f"한 변이 {a}cm인 정사각형의 둘레는 몇 cm인가요?", 4*a),
            (f"{a*100}원의 {b}%는 몇 원인가요?", a*b),
            (f"{a}시간 {b}분은 총 몇 분인가요?", 60*a+b),
            (f"시속 {a}km로 {b}시간 이동한 거리는 몇 km인가요?", a*b),
            (f"상자 {b}개에 사과가 {a}개씩 있고 {c}개를 먹었습니다. 남은 수는?", a*b-c),
            (f"{a}개를 한 봉지에 최대 {b}개씩 담습니다. 최소 봉지 수는?", (a+b-1)//b),
            (f"Python에서 xs = {xs}일 때 sum(xs[:{b % 4 + 1}])의 값은?", sum(xs[:b%4+1])),
            (f"Python에서 xs = {xs}일 때 xs[-1]의 값은?", xs[-1]),
            (f"Python에서 xs = {xs}일 때 max(xs) 값은?", max(xs)),
            (f"Python에서 xs = {xs}일 때 min(xs) 값은?", min(xs)),
            (f"Python에서 xs = {xs}일 때 len(set(xs))의 값은?", len(set(xs))),
            (f"{a}에서 {b}씩 {c}번 더하면 얼마인가요?", a+b*c),
        ]
        q, answer = tasks[kind]
        if q in seen:
            continue
        seen.add(q)
        deltas = [-3, -2, -1, 1, 2, 3]
        if kind in (9, 14):
            # Package and set sizes must remain positive.
            deltas = [delta for delta in deltas if answer + delta >= 1]
        delta1 = rng.choice(deltas)
        delta2 = rng.choice([delta for delta in deltas if delta != delta1])
        yield dict(q=q, final=f"정답: {answer}", wrong=f"정답: {answer + delta1}",
                   wrong2=f"정답: {answer + delta2}",
                   value=answer, kind=kind)
        i += 1


def copy_cases(count, seed=42, held_out=False):
    """Copy a code from a record. IDs are disjoint across splits."""
    rng = random.Random(seed + (100003 if held_out else 0))
    codes = "ABCD"
    for i in range(count):
        code = rng.choice(codes)
        wrong = rng.choice([c for c in codes if c != code])
        wrong2 = rng.choice([c for c in codes if c != code and c != wrong])
        record = i + (100000 if held_out else 0)
        yield dict(q=f"기록 {record}. 그대로 답할 코드: {code}",
                   final=f"정답: {code}", wrong=f"정답: {wrong}", wrong2=f"정답: {wrong2}",
                   value=code, kind=16)


ITEMS = ("사과", "배", "감", "귤", "포도", "자두", "매실", "앵두", "수박", "참외", "레몬", "키위",
         "망고", "대추", "밤", "호두")


def lookup_cases(count, seed=42, held_out=False, keys=6):
    """Look up one value among ``keys`` distinct ones in the prompt.

    Difficulty grows with ``keys``. Wrong drafts are other values from the same record,
    so a verifier has to reread the record to tell them apart.
    """
    if not 3 <= keys <= len(ITEMS):
        raise ValueError(f"keys must be between 3 and {len(ITEMS)}")
    rng = random.Random(seed + (100003 if held_out else 0) + 7 * keys)
    for i in range(count):
        names = rng.sample(ITEMS, keys)
        values = rng.sample(range(10, 100), keys)
        target = rng.randrange(keys)
        others = [v for j, v in enumerate(values) if j != target]
        wrong, wrong2 = rng.sample(others, 2)
        record = i + (100000 if held_out else 0)
        listing = ", ".join(f"{name} {value}" for name, value in zip(names, values))
        yield dict(q=f"기록 {record}: {listing}. {names[target]}의 개수는?",
                   final=f"정답: {values[target]}", wrong=f"정답: {wrong}", wrong2=f"정답: {wrong2}",
                   value=values[target], kind=18)


def binary_cases(count, seed=42, held_out=False):
    """Two-code record lookup for a controlled correction experiment."""
    rng = random.Random(seed + (100003 if held_out else 0))
    for i in range(count):
        code = rng.choice("AB")
        wrong = "B" if code == "A" else "A"
        record = i + (100000 if held_out else 0)
        yield dict(q=f"{code}\n기록 {record}. 첫 글자를 답하세요.",
                   final=code, wrong=wrong, value=code, kind=17)


def write(path, count, held_out=False, task="math"):
    from data.output_paths import require_new_output
    path = Path(path)
    require_new_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        generator = {"math": cases, "copy": copy_cases, "binary": binary_cases, "lookup": lookup_cases}[task]
        for case in generator(count, held_out=held_out):
            for row in self_check_rows(case, "local-verified-tasks"):
                row["split"] = "test" if held_out else "train"
                row["task_kind"] = case["kind"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--count", type=int, default=2000)
    p.add_argument("--held-out", action="store_true")
    p.add_argument("--task", choices=("math", "copy", "binary", "lookup"), default="math")
    a = p.parse_args()
    if not 1 <= a.count <= 12000:
        p.error("count must be between 1 and 12000")
    write(a.out, a.count, a.held_out, a.task)


if __name__ == "__main__":
    main()
