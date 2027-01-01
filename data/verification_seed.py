"""Original answer examples that teach the assistant to check before answering."""
import argparse
import json
import os

CASES = [
    ("17 + 25는 얼마인가요?", "17+25를 계산하면 42입니다. 확인: 17+20=37이고 나머지 5를 더하면 42입니다. 최종 답은 42입니다."),
    ("200의 15%를 구하세요.", "200×0.15=30입니다. 확인: 10%는 20, 5%는 10이므로 합계가 30입니다. 최종 답은 30입니다."),
    ("정사각형의 한 변이 6cm일 때 넓이를 구하세요.", "넓이는 한 변×한 변이므로 6×6=36입니다. 확인: 단위는 cm²입니다. 최종 답은 36cm²입니다."),
    ("모든 고양이는 포유류다. 나비는 고양이다. 결론은?", "주어진 전제만 따르면 나비는 고양이이고 모든 고양이는 포유류이므로 나비는 포유류입니다. 확인: 결론은 두 전제에서 논리적으로 이어집니다."),
    ("파이썬에서 리스트 [3, 5, 8]의 원소 개수를 구하는 코드를 주세요.", "`len([3, 5, 8])`을 사용합니다. 확인: 리스트에는 3, 5, 8의 세 원소가 있으므로 결과는 3입니다."),
    ("물이 해수면에서 표준 대기압으로 끓는 온도는 몇 도인가요?", "표준 대기압에서 물은 약 섭씨 100도에 끓습니다. 확인: 이 값은 표준 대기압 조건에 해당하며 압력이 달라지면 끓는점도 달라집니다."),
    ("1시간 45분은 총 몇 분인가요?", "1시간은 60분이므로 60+45=105분입니다. 확인: 단위를 분으로 통일했습니다. 최종 답은 105분입니다."),
    ("삼각형의 내각 합은 몇 도인가요?", "평면 유클리드 기하에서 삼각형의 내각 합은 180도입니다. 확인: 세 내각의 합은 직선각과 같습니다."),
]


def self_check_rows(case, source="self-authored-seed"):
    """Accepted and corrected drafts with one rejection target per wrong draft."""
    question, answer = (case["q"], case["final"]) if isinstance(case, dict) else case
    prompt = f"<|user|>\n{question}\n<|assistant|>\n"
    common = dict(source=source, group="review", license="MIT", prompt=prompt,
                  protocol="check-v1")
    yield dict(common, draft=answer, verification_targets=[1], verification_label=1)
    if isinstance(case, dict) and "wrong" in case:
        yield dict(common, draft=case["wrong"], revision=answer,
                   verification_targets=[0, 1], verification_label=1)
        if "wrong2" in case:
            # Vary equality and correctness independently so the verifier
            # cannot use draft/revision identity as a correctness shortcut.
            yield dict(common, draft=case["wrong"], revision=case["wrong2"],
                       verification_targets=[0, 0], verification_only=True)
            yield dict(common, draft=answer, revision=case["wrong"],
                       verification_targets=[1, 0], verification_only=True)
            yield dict(common, draft=answer, revision=answer,
                       verification_targets=[1, 1], verification_only=True)
            yield dict(common, draft=case["wrong"], revision=case["wrong"],
                       verification_targets=[0, 0], verification_only=True)


def main():
    from data.output_paths import require_new_output
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="work/sft-verification.jsonl")
    a = p.parse_args()
    require_new_output(a.out)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as stream:
        count = 0
        wrong_answers = ["41입니다.", "15입니다.", "12cm²입니다.", "나비는 조류입니다.",
                         "len([3, 5])로 2를 구합니다.", "약 80도입니다.", "95분입니다.", "90도입니다."]
        wrong_answers_2 = ["43입니다.", "25입니다.", "48cm²입니다.", "나비는 파충류입니다.",
                           "len([3, 5, 8, 9])로 4를 구합니다.", "약 120도입니다.", "110분입니다.", "270도입니다."]
        for (question, answer), wrong, wrong2 in zip(CASES, wrong_answers, wrong_answers_2, strict=True):
            for row in self_check_rows(dict(q=question, final=answer, wrong=wrong, wrong2=wrong2)):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    print(f"wrote {count} verification examples")


if __name__ == "__main__":
    main()
