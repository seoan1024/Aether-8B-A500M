"""Reproducible Korean exercises with answers computed locally, without a teacher."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from data.verification_seed import self_check_rows

COUNTS = {"arithmetic": 12000, "python": 10000, "long": 8000, "review": 4800}
FENCE = chr(96) * 3


def arithmetic(rng, kind, offset):
    a, b, c = offset + rng.randint(12, 180), rng.randint(3, 32), rng.randint(2, 11)
    if kind == 0:
        return (f"한 상자에 연필이 {a}자루씩 있습니다. {b}상자에서 {c}자루를 꺼내면 몇 자루가 남나요?",
                f"전체는 {a}×{b}={a*b}자루이고, 꺼낸 수를 빼면 {a*b}−{c}={a*b-c}입니다.", a*b-c)
    if kind == 1:
        return (f"{a*100}원짜리 상품을 {b}% 할인받고 배송비 {c*100}원을 더하면 총 몇 원인가요?",
                f"할인액은 {a*100}×{b}/100={a*b}원입니다. 가격에서 빼고 배송비를 더합니다.", a*(100-b)+c*100)
    if kind == 2:
        return (f"가로 {a}m, 세로 {b}m인 직사각형 밭의 둘레에 울타리를 칩니다. 입구 {c}m를 비우면 몇 m가 필요한가요?",
                f"둘레는 2×({a}+{b})={2*(a+b)}m이고 입구 길이 {c}m를 뺍니다.", 2*(a+b)-c)
    if kind == 3:
        return (f"기차가 시속 {a}km로 {b}시간 달린 뒤 시속 {a+c}km로 {c}시간 달렸습니다. 총 몇 km를 갔나요?",
                f"각 구간에서 이동한 거리 {a*b}km와 {(a+c)*c}km를 더합니다.", a*b+(a+c)*c)
    if kind == 4:
        return (f"쿠키 {a*b+c}개를 한 봉지에 최대 {b}개씩 포장하려면 봉지가 최소 몇 개 필요할까요?",
                f"{a*b+c} ÷ {b}의 몫은 {(a*b+c)//b}, 나머지는 {c%b}입니다. 나머지가 있으면 한 봉지를 더 씁니다.",
                (a*b+c+b-1)//b)
    return (f"영화 {b}편은 각각 {a}분입니다. 영화 사이에만 {c}분씩 쉬면 총 몇 분이 걸리나요?",
            f"상영 시간은 {a*b}분, 휴식은 {b-1}번으로 총 {(b-1)*c}분입니다.", a*b+(b-1)*c)


def coding(rng, kind, offset):
    xs = rng.sample(range(offset - 40, offset + 81), rng.randint(5, 10))
    k = rng.randint(2, 5)
    if kind == 0:
        return (f"파이썬에서 xs = {xs}일 때 sum(xs[::{k}])의 값은?",
                f"인덱스 0부터 {k}칸씩 이동하면 {xs[::k]}입니다. 이 원소들을 더합니다.", sum(xs[::k]))
    if kind == 1:
        return (f"Python에서 xs = {xs}입니다. sum(x % {k} == 0 for x in xs)는 무엇을 반환하나요?",
                f"{k}의 배수인 원소는 {[x for x in xs if x % k == 0]}입니다. 참인 항목마다 1을 더합니다.",
                sum(x % k == 0 for x in xs))
    if kind == 2:
        return (f"리스트 {xs}를 오름차순으로 정렬한 후 파이썬 인덱스 -{k}로 읽는 값은?",
                f"정렬 결과는 {sorted(xs)}입니다. 뒤에서 {k}번째 항목을 읽습니다.", sorted(xs)[-k])
    if kind == 3:
        q = f"정수 리스트 xs에서 {k}의 배수만 원래 순서대로 반환하는 Python 함수 multiples를 작성하고 {xs}로 예를 드세요."
        code = f"def multiples(xs):\n    return [x for x in xs if x % {k} == 0]"
        demo = f"multiples({xs})의 결과는 {[x for x in xs if x % k == 0]}입니다."
    elif kind == 4:
        q = f"파이썬에서 xs = {xs}일 때 앞의 {k}개 합을 구하려고 sum(xs[:{k-1}])를 썼어요. 고치고 결과도 설명해 주세요."
        code = f"result = sum(xs[:{k}])"
        demo = f"종료 인덱스는 제외됩니다. {xs[:k]}의 합은 {sum(xs[:k])}입니다."
    else:
        q = f"Python으로 리스트 {xs}를 길이 {k}씩 순서대로 나누는 함수를 작성해 주세요. 마지막 묶음은 짧아도 됩니다."
        code = f"def chunks(xs):\n    return [xs[i:i+{k}] for i in range(0, len(xs), {k})]"
        demo = f"chunks({xs})의 결과는 {[xs[i:i+k] for i in range(0, len(xs), k)]}입니다."
    return q, f"{FENCE}python\n{code}\n{FENCE}\n{demo}", None


def records(rng, kind, offset, limit, tok):
    # Look up two orders in one table and join them with a separately shuffled table.
    target = int(limit * rng.uniform(0.68, 0.97))
    count = max(4, min(400, (target - 90) // 12))
    shrunk = False
    while True:
        orders = rng.sample(range(1000 + offset, 2000 + offset), count)
        products = rng.sample(range(3000 + offset, 4000 + offset), count)
        stock = rng.sample(range(1, 999), count)
        i, j = rng.sample(range(count), 2)
        catalog = list(zip(products, stock))
        rng.shuffle(catalog)
        links = "\n".join(f"{a} P{b}" for a, b in zip(orders, products))
        quantities = "\n".join(f"P{b} {n}" for b, n in catalog)
        task = "재고 합계를" if kind % 2 else "재고 차이의 절댓값을"
        q = (f"주문번호 상품코드\n{links}\n상품코드 재고\n{quantities}\n"
             f"두 주문({orders[i]}, {orders[j]})에 해당하는 상품의 {task} 구하세요. 상품코드도 밝혀 주세요.")
        op = "+" if kind % 2 else "−"
        a, b = sorted((stock[i], stock[j]), reverse=True)
        value = a + b if kind % 2 else a - b
        answer = (f"P{products[i]}의 재고는 {stock[i]}개, P{products[j]}의 재고는 {stock[j]}개입니다. "
                  f"{a}{op}{b}={value}개입니다.")
        if tok is None:
            return q, answer, None
        # SFT closes the answer with <|check|> (when the tokenizer has it) and <|eos|>.
        closing = 2 if tok.token_to_id("<|check|>") is not None else 1
        size = sum(len(tok.encode(part).ids) for part in ("<|user|>\n" + q + "\n", "<|assistant|>\n", answer)) + closing
        if size <= limit and (shrunk or size >= target * 0.85 or count == 400):
            return q, answer, None
        if size > limit and count == 4:
            raise ValueError("Sequence limit too short for a complete context exercise")
        if size > limit:
            count = max(4, min(count-1, int(count * target / size)))
            # Never expand again after shrinking.
            shrunk = True
        else:
            count = min(400, max(count+1, int(count * target / size)))


def review_case(rng, i, offset):
    kind = (i // 2) % 10
    # Both candidates use the same wording and formatting. Only the calculation
    # and its result differ, so a verifier must inspect the task evidence.
    a, b, c = offset + rng.randint(12, 180), rng.randint(3, 32), rng.randint(2, 11)
    if kind < 6:
        # Reuse the operands in the generated question by constructing the
        # paired problem here from the same values.
        if kind == 0:
            q = f"한 상자에 연필이 {a}자루씩 있습니다. {b}상자에서 {c}자루를 꺼내면 몇 자루가 남나요?"
            expr, value = f"{a}×{b}−{c}", a*b-c
        elif kind == 1:
            q = f"{a*100}원짜리 상품을 {b}% 할인받고 배송비 {c*100}원을 더하면 총 몇 원인가요?"
            expr, value = f"{a*100}−{a}×{b}+{c*100}", a*(100-b)+c*100
        elif kind == 2:
            q = f"가로 {a}m, 세로 {b}m인 직사각형 밭의 둘레에 울타리를 칩니다. 입구 {c}m를 비우면 몇 m가 필요한가요?"
            expr, value = f"2×({a}+{b})−{c}", 2*(a+b)-c
        elif kind == 3:
            q = f"기차가 시속 {a}km로 {b}시간 달린 뒤 시속 {a+c}km로 {c}시간 달렸습니다. 총 몇 km를 갔나요?"
            expr, value = f"{a}×{b}+{a+c}×{c}", a*b+(a+c)*c
        elif kind == 4:
            q = f"쿠키 {a*b+c}개를 한 봉지에 최대 {b}개씩 포장하려면 봉지가 최소 몇 개 필요할까요?"
            value = (a*b+c+b-1)//b
            expr = f"({a*b+c}+{b}−1) // {b}"
        else:
            q = f"영화 {b}편은 각각 {a}분입니다. 영화 사이에만 {c}분씩 쉬면 총 몇 분이 걸리나요?"
            expr, value = f"{a}×{b}+({b}−1)×{c}", a*b+(b-1)*c
    elif kind < 9:
        xs = rng.sample(range(offset - 40, offset + 81), rng.randint(5, 10))
        if kind == 6:
            q = f"파이썬에서 xs = {xs}일 때 sum(xs[::{b}])의 값은?"
            expr, value = f"sum(xs[::{b}])", sum(xs[::b])
        elif kind == 7:
            q = f"Python에서 xs = {xs}입니다. sum(x % {b} == 0 for x in xs)는 무엇을 반환하나요?"
            expr, value = f"sum(x % {b} == 0 for x in xs)", sum(x % b == 0 for x in xs)
        else:
            k = min(b, len(xs))
            q = f"리스트 {xs}를 오름차순으로 정렬한 후 파이썬 인덱스 -{k}로 읽는 값은?"
            expr, value = f"sorted(xs)[-{k}]", sorted(xs)[-k]
    else:
        a, b, c = rng.sample(range(offset + 100, offset + 900), 3)
        q = f"물품 {a}는 선반 {b}에, 물품 {b}는 선반 {c}에 있습니다. 물품 {a}의 선반 번호는?"
        expr, value = f"물품 {a}의 선반 번호", b
    deltas = (-2, -1, 1, 2)
    if kind == 7:
        # This task asks for a count, so keep every generated candidate valid.
        deltas = tuple(delta for delta in deltas if value + delta >= 0)
    delta1 = rng.choice(deltas)
    delta2 = rng.choice(tuple(delta for delta in deltas if delta != delta1))
    def answer(result):
        return f"{expr}의 값은 {result}입니다. 정답은 {result}입니다."
    return dict(q=q, final=answer(value), wrong=answer(value + delta1),
                wrong2=answer(value + delta2), value=value)


def exercises(limit=2048, tok=None, count=None, held_out=False):
    offset = 5000 if held_out else 0
    for index, (group, default) in enumerate(COUNTS.items()):
        rng = random.Random(42 + index + offset)
        seen = set()
        for i in range(count or default):
            while True:
                if group == "review":
                    case = review_case(rng, i, offset + 250)
                    q = case["q"]
                elif group == "long":
                    q, answer, value = records(rng, i, offset, limit, tok)
                else:
                    task = arithmetic if group == "arithmetic" else coding
                    q, answer, value = task(rng, i % 6, offset)
                if q not in seen:
                    seen.add(q)
                    break
            if group == "review":
                yield from self_check_rows(case, "local-exercises")
            else:
                if value is not None:
                    answer += f" 정답은 {value}입니다."
                yield dict(source="local-exercises", group=group, license="MIT",
                           messages=[dict(role="user", content=q), dict(role="assistant", content=answer)])


def main():
    from data.output_paths import require_new_output
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokenizer")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--count", type=int, help="cases per group for small offline checks")
    p.add_argument("--held-out", action="store_true", help="separate input ranges for local probes")
    a = p.parse_args()
    require_new_output(a.out)
    if a.count is not None and not 1 <= a.count <= 12000:
        p.error("--count must be between 1 and 12000")
    tok = None
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with a.out.open("w", encoding="utf-8") as stream:
        for row in exercises(a.seq_len, tok, a.count, a.held_out):
            row["split"] = "test" if a.held_out else "train"
            counts[row["group"]] += 1
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
