"""Small, offline checks for the single Aether-8B-A500M profile."""
import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from data.exercises import review_case
from data.fingerprints import training_fingerprint
from data.output_paths import require_new_output
from data.verification_seed import self_check_rows
from inference.generate import decode_completion
from model import Aether8B, ModelConfig
from model.export import CHAT_TEMPLATE
from model.model import balanced_binary_loss
from training.sft import SFT

ROOT = Path(__file__).resolve().parents[1]


def tiny():
    """Small tensors exercise the same implementation without allocating 8B weights."""
    return ModelConfig(vocab_size=32, hidden_size=16, num_layers=2,
                       num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                       num_experts=4, expert_intermediate_size=8, shared_intermediate_size=8,
                       embedding_rank=8, check_token_id=4, revision_token_id=5,
                       protocol_eos_token_id=6, protocol_assistant_token_id=3)


def tokenizer():
    vocab = {s: i for i, s in enumerate(
        ["<unk>", "<|system|>", "<|user|>", "<|assistant|>", "<|check|>",
         "<|revision|>", "<|eos|>", "<|pad|>", "word"])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(list(vocab)[1:8])
    return tok


class AetherTest(unittest.TestCase):

    def test_meta_parameter_count_matches_profile(self):
        config = ModelConfig()
        with torch.device("meta"):
            base = Aether8B(config)
            verified = Aether8B(replace(
                config, check_token_id=0, revision_token_id=1, protocol_eos_token_id=2
            ))
        from model.parameter_count import count
        base_count = sum(parameter.numel() for parameter in base.parameters())
        verified_count = sum(parameter.numel() for parameter in verified.parameters())
        self.assertEqual(base_count, 8_001_473_025)
        self.assertEqual(verified_count, 8_001_801_985)
        self.assertEqual(base_count, count(config)["total"])
        self.assertEqual(verified_count, count(replace(
            config, check_token_id=0, revision_token_id=1, protocol_eos_token_id=2
        ))["total"])
        from model.parameter_count import training_cost
        cost = training_cost(config, 98_256_000_000, 2048)
        self.assertAlmostEqual(cost["flops"] / 1e20, 3.44, places=2)
        self.assertEqual(cost["state_bytes"], 16 * base_count)
        # Where and with how many heads the verifier rereads does not change its size.
        with torch.device("meta"):
            reread = Aether8B(replace(config, check_token_id=0, revision_token_id=1, protocol_eos_token_id=2,
                                      verifier_evidence_layer=16, verifier_evidence_heads=4))
        self.assertEqual(sum(parameter.numel() for parameter in reread.parameters()), verified_count)
        for bad in (dict(verifier_evidence_layer=32), dict(verifier_evidence_layer=-1),
                    dict(verifier_evidence_heads=3)):
            with self.assertRaises(ValueError):
                replace(config, **bad)

    def test_right_padding_token_mask_keeps_causal_attention(self):
        model = Aether8B(tiny()).eval()
        ids = torch.tensor([[8, 9, 10, 11], [8, 9, 7, 7]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
        with torch.no_grad():
            padded = model(ids, token_mask=mask)["logits"]
            unpadded = model(ids[1:2, :2])["logits"]
        torch.testing.assert_close(padded[1, :2], unpadded[0], atol=1e-5, rtol=1e-5)

    def test_training_and_cache(self):
        model = Aether8B(tiny())
        ids = torch.tensor([[8, 9, 3, 10, 4, 5, 11, 4]])
        labels = torch.full_like(ids, -1)
        labels[0, 4], labels[0, 6] = 0, 1
        out = model(ids, labels=ids, verification_token_labels=labels, return_logits=False)
        loss = out["loss"] + out["verification_loss"] + .01 * out["router_aux_loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(model.verifier_evidence.q.weight.grad.abs().sum().item(), 0)
        torch.optim.AdamW(model.parameters(), lr=.001).step()
        model.eval()
        with torch.no_grad():
            full = model(ids)["logits"]
            prefix = model(ids[:, :5], use_cache=True)
            tail = model(ids[:, 5:], past=prefix["past"], use_cache=True)
            torch.testing.assert_close(full[:, :5], prefix["logits"], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(full[:, 5:], tail["logits"], atol=1e-5, rtol=1e-5)

    def test_left_padding_and_cached_step(self):
        for evidence in (dict(), dict(verifier_evidence_layer=1, verifier_evidence_heads=2)):
            with self.subTest(**evidence):
                self.check_left_padding_and_cached_step(Aether8B(replace(tiny(), **evidence)).eval())

    def check_left_padding_and_cached_step(self, model):
        ids = torch.tensor([[0, 0, 8, 9, 10, 11],
                            [0, 8, 9, 10, 11, 12]])
        mask = torch.tensor([[0, 0, 1, 1, 1, 1],
                             [0, 1, 1, 1, 1, 1]])
        with torch.no_grad():
            padded = model(ids, attention_mask=mask)["logits"]
            self.assertTrue(torch.isfinite(padded).all())
            for row, start in ((0, 2), (1, 1)):
                plain = model(ids[row:row + 1, start:])["logits"]
                torch.testing.assert_close(padded[row, start:], plain[0], atol=1e-5, rtol=1e-5)

            prefix = model(ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
            next_ids = torch.tensor([[13], [14]])
            full_ids = torch.cat((ids[:, :-1], next_ids), dim=1)
            full_mask = torch.cat((mask[:, :-1], torch.ones(2, 1, dtype=mask.dtype)), dim=1)
            full = model(full_ids, attention_mask=full_mask)["logits"]
            cached = model(next_ids, attention_mask=full_mask, past=prefix["past"],
                           use_cache=True)["logits"]
            self.assertTrue(torch.isfinite(cached).all())
            torch.testing.assert_close(cached[:, -1], full[:, -1], atol=1e-5, rtol=1e-5)

    def test_review_data(self):
        rng = random.Random(42)
        for i in range(4800):
            case = review_case(rng, i, 250)
            self.assertNotEqual(case["final"], case["wrong"])
            self.assertNotEqual(case["final"], case["wrong2"])
            self.assertNotEqual(case["wrong"], case["wrong2"])
            self.assertNotIn("잘못", case["wrong"])
        rows = list(self_check_rows({"q": "1+1?", "final": "2", "wrong": "3", "wrong2": "4"}))
        self.assertEqual(len(rows), 6)
        self.assertEqual([r.get("verification_label") for r in rows[:2]], [1, 1])
        self.assertEqual(rows[1]["verification_targets"], [0, 1])
        self.assertEqual(rows[2]["verification_targets"], [0, 0])
        self.assertTrue(rows[2]["verification_only"])
        self.assertEqual((rows[3]["draft"], rows[3]["revision"], rows[3]["verification_targets"]),
                         ("2", "3", [1, 0]))
        self.assertEqual((rows[4]["draft"], rows[4]["revision"], rows[4]["verification_targets"]),
                         ("2", "2", [1, 1]))
        self.assertEqual((rows[5]["draft"], rows[5]["revision"], rows[5]["verification_targets"]),
                         ("3", "3", [0, 0]))
        self.assertTrue(rows[5]["verification_only"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.jsonl"
            path.write_text(json.dumps(rows[2]) + "\n", encoding="utf-8")
            item = SFT(path, tokenizer(), limit=64)[0]
            self.assertTrue((item["labels"] == -100).all())
            self.assertEqual(item["verification_token_labels"][item["input_ids"] == 4].tolist(), [0, 0])
        one_positive = balanced_binary_loss(torch.zeros(5), torch.tensor([1., 0., 0., 0., 0.]), torch.ones(5))
        four_positive = balanced_binary_loss(torch.zeros(5), torch.tensor([1., 1., 1., 1., 0.]), torch.ones(5))
        torch.testing.assert_close(one_positive, four_positive)
        tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer(), eos_token="<|eos|>",
                                      additional_special_tokens=["<|check|>", "<|revision|>"])
        ids = [8, 4, 5, 8, 4, 5, 4]
        self.assertEqual(decode_completion(tok, ids, 0), "word")

    def test_general_review_from_public_rows(self):
        from data.general_review import general_review
        from data.sft import examples
        context = "세종은 1397년에 태어났다. 훈민정음은 1443년에 창제되었다."
        raw = {
            "qasc": [{"question": "질문?", "fact1": "가", "fact2": "나", "answerKey": "B",
                      "choices": {"label": list("ABCD"), "text": ["일; 하나", "둘", "셋", "넷"]}}],
            "nli": [{"premise": "전제", "hypothesis": "가설", "label": 2}],
            "gsm8k": [{"question": "How many?", "answer": "2+3=<<2+3=5>>5.\n#### 1,005"}],
            "translation": [{"ko": "그는 1995년에 왔다.", "en": "He came in 1995."},
                            {"ko": "숫자가 없습니다.", "en": "There is no number."}],
            "kosquad": [{"context": context, "question": q, "answers": {"text": a}} for q, a in
                        (("언제 태어났나?", ["1397년"]), ("무엇을 창제했나?", ["훈민정음"]), ("수도는?", []))],
        }
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for group, rows in raw.items():
                path = Path(tmp) / f"sft-{group}.jsonl"
                with path.open("w", encoding="utf-8") as stream:
                    for i, row in enumerate(rows):
                        for messages in examples(group, row, i):
                            stream.write(json.dumps({"group": group, "messages": messages, "source": group,
                                                     "license": "CC", "revision": "sha", "split": "train"}) + "\n")
                paths.append(path)
            rows = list(general_review(paths, per_group=10))
            out = Path(tmp) / "review.jsonl"
            out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            data = SFT(out, tokenizer(), limit=512)
        cases = {row["origin_group"]: row for row in rows if row["verification_targets"] == [0, 1]}
        # The translation row without numbers has no rule-based wrong answer.
        self.assertEqual(len(rows), 6 * 7)
        self.assertEqual(set(cases), set(raw))
        self.assertTrue(all(row["group"] == "general_review" and row["source_revision"] == "sha"
                            and row["license"] == "CC" for row in rows))
        self.assertEqual(cases["qasc"]["revision"], "정답: B. 둘")
        self.assertIn(cases["qasc"]["draft"], ("정답: A. 일; 하나", "정답: C. 셋", "정답: D. 넷"))
        self.assertIn(cases["nli"]["draft"], ("함의", "중립"))
        self.assertTrue(cases["gsm8k"]["draft"].startswith("2+3=5.\nAnswer: 1,00"))
        self.assertNotEqual(cases["gsm8k"]["draft"], cases["gsm8k"]["revision"])
        self.assertNotIn("1995", cases["translation"]["draft"])
        for row in rows:
            if row["origin_group"] == "kosquad" and "revision" in row and row["verification_targets"] == [0, 1]:
                self.assertNotEqual(row["draft"], row["revision"])
        self.assertEqual(data.skipped, 0)
        self.assertEqual(len(data.groups["general_review"]), len(rows))

    def test_long_records_fit_sft_limit(self):
        # SFT closes each answer with <|check|> and <|eos|>; sized records must still fit.
        from tokenizers import trainers
        from data.exercises import records
        # A small byte-level BPE gives the fine length granularity of the real tokenizer.
        specials = ["<|system|>", "<|user|>", "<|assistant|>", "<|check|>",
                    "<|revision|>", "<|eos|>", "<|pad|>"]
        rng = random.Random(1)
        corpus = ["\n".join(records(rng, i, 0, 2048, None)[:2]) for i in range(40)]
        tok = Tokenizer(models.BPE(unk_token="<|pad|>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.train_from_iterator(corpus, trainers.BpeTrainer(
            vocab_size=400, special_tokens=specials, show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "long.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                rng = random.Random(0)
                for i in range(60):
                    q, answer, _ = records(rng, i, 0, 256, tok)
                    stream.write(json.dumps({"group": "long", "messages": [
                        {"role": "user", "content": q}, {"role": "assistant", "content": answer}]}) + "\n")
            data = SFT(path, tok, limit=256)
            self.assertEqual(data.skipped, 0)
            self.assertEqual(len(data), 60)

    def test_sft_prompt_tokens_match_chat_template(self):
        # Byte-level BPE merges a role marker's newline with leading whitespace
        # in the turn, so each turn must be encoded as one text like the template.
        from tokenizers import trainers
        specials = ["<|system|>", "<|user|>", "<|assistant|>", "<|check|>",
                    "<|revision|>", "<|eos|>", "<|pad|>"]
        tok = Tokenizer(models.BPE(unk_token="<|pad|>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.train_from_iterator(["\n\n  질문 본문입니다.\n 답변입니다.\n"] * 50, trainers.BpeTrainer(
            vocab_size=400, special_tokens=specials, show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|eos|>")
        fast.chat_template = CHAT_TEMPLATE
        messages = [{"role": "system", "content": " 답변입니다."},
                    {"role": "user", "content": "\n\n  질문 본문입니다."},
                    {"role": "assistant", "content": "답변입니다."}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(json.dumps({"messages": messages}) + "\n", encoding="utf-8")
            ids = SFT(path, tok, limit=128)[0]["input_ids"].tolist()
        prompt = fast.apply_chat_template(messages[:2], add_generation_prompt=True, return_dict=False)
        self.assertEqual(ids[:len(prompt)], prompt)
        answer = tok.encode("답변입니다.").ids
        self.assertEqual(ids[len(prompt):], answer + [tok.token_to_id("<|check|>"), tok.token_to_id("<|eos|>")])

    def test_plain_sft_and_chat_format(self):
        tok = tokenizer()
        messages = [{"role": "user", "content": "word"},
                    {"role": "assistant", "content": "word"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(json.dumps({"messages": messages}) + "\n", encoding="utf-8")
            row = SFT(path, tok, limit=64)[0]
            self.assertTrue((row["verification_token_labels"] == -1).all())
            fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|eos|>")
            fast.chat_template = CHAT_TEMPLATE
            expected = fast.apply_chat_template(messages, return_dict=False)
            self.assertEqual(row["input_ids"].tolist(), expected)
            check = row["input_ids"].tolist().index(4)
            self.assertEqual(row["labels"][check + 1].item(), -100)
            # The no-check baseline ends the answer with a trained EOS and no protocol token.
            bare = SFT(path, tok, limit=64, protocol=False)[0]
            self.assertNotIn(4, bare["input_ids"].tolist())
            self.assertEqual((bare["input_ids"][-1].item(), bare["labels"][-1].item()), (6, 6))

    def test_checkpoint_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok = root / "tokenizer.json"
            tokenizer().save(str(tok))
            model = Aether8B(tiny()).eval()
            model.save_pretrained(root / "model.pt", tokenizer=tok)
            restored = Aether8B.from_checkpoint(root / "model.pt", tokenizer=tok)
            torch.testing.assert_close(model.state_dict(), restored.state_dict())
            model.save_pretrained(root / "hf", tokenizer=tok, safe_serialization=True)
            exported = Aether8B.from_checkpoint(root / "hf")
            torch.testing.assert_close(model.state_dict(), exported.state_dict())
            with self.assertRaises(FileExistsError):
                require_new_output(root / "model.pt")

    def test_data_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.bin"
            np.asarray([1, 2, 3], dtype="<u2").tofile(path)
            with self.assertRaises(ValueError):
                training_fingerprint(path, 8, "tokenizer")
            digest = training_fingerprint(path, 8, "tokenizer", allow_unverified=True)
            Path(str(path) + ".meta.json").write_text(
                json.dumps({"sha256": digest, "tokenizer_sha256": "tokenizer"}), encoding="utf-8")
            training_fingerprint(path, 8, "tokenizer")
            np.asarray([1, 2, 4], dtype="<u2").tofile(path)
            with self.assertRaises(ValueError):
                training_fingerprint(path, 8, "tokenizer")

    def test_cli_preview_and_chat(self):
        from aether.cli import main
        with patch("sys.argv", ["aether", "train", "--dry-run"]), contextlib.redirect_stdout(io.StringIO()) as output:
            main()
        self.assertIn("8,001,801,985", output.getvalue())
        with patch("sys.argv", ["aether", "chat", "hello"]), patch("inference.generate.main") as generate:
            main()
        self.assertEqual(generate.call_args.args[0][-1], "hello")


if __name__ == "__main__":
    unittest.main()
