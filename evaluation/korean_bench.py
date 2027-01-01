"""Closed-form option likelihood scoring on an official Korean multiple-choice subset."""
import ast, json, re, torch
from datasets import load_dataset
from huggingface_hub import HfApi
from tokenizers import Tokenizer
from tqdm import tqdm
from model import Aether8B
from data.output_paths import ensure_separate_output, atomic_text_output

def parse_choices(row):
    """HAE-RAE stores options as a serialized list in some subsets."""
    options = row["options"]
    if isinstance(options, str):
        try:
            options = ast.literal_eval(options.strip())
        except (SyntaxError, ValueError) as exc:
            raise ValueError("expected a serialized list of HAE-RAE options") from exc
    if (not isinstance(options, (list, tuple)) or not 2 <= len(options) <= 26
            or not all(isinstance(item, str) and item.strip() for item in options)):
        raise ValueError("expected multiple nonempty HAE-RAE choices")
    label = str(row["answer"]).strip().upper()
    match = re.fullmatch(r"\(([A-Z])\)|([A-Z])", label)
    if not match or ord(match[1] or match[2]) - ord("A") >= len(options):
        raise ValueError("HAE-RAE answer does not match an available choice")
    return options, match[1] or match[2]


def evaluate_haerae(checkpoint, tokenizer_path, subset="correct_definition_matching", split="test", output="evaluation/results/haerae.json", length_norm=False):
    ensure_separate_output(output, checkpoint, tokenizer_path)
    repo="HAERAE-HUB/HAE_RAE_BENCH_1.1"
    revision=HfApi().dataset_info(repo).sha
    data=load_dataset(repo,subset,split=split,revision=revision,trust_remote_code=False)
    model=Aether8B.from_checkpoint(checkpoint,tokenizer=tokenizer_path)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model.to(device,dtype=torch.bfloat16 if device=="cuda" else torch.float32).eval()
    tok=Tokenizer.from_file(str(tokenizer_path))
    hits=0
    rows=[]
    for row in tqdm(data,desc=f"HAE-RAE {subset}",unit="item"):
        options, gold = parse_choices(row)
        # Encode the prompt like the chat template and training/sft.py; the answer stays one string as in SFT.
        prefix=tok.encode("<|user|>\n"+str(row["query"])+"\n<|assistant|>\n").ids
        scores=[]
        for i,option in enumerate(options):
            label=chr(65+i)
            suffix=tok.encode("정답: "+label+". "+str(option)).ids
            ids=torch.tensor([prefix+suffix],dtype=torch.long,device=device)
            # Only the positions predicting suffix tokens need vocabulary logits.
            with torch.inference_mode():
                logits = model(ids[:, :-1], logits_to_keep=len(suffix))["logits"][0].float()
            token_ids = ids[0, len(prefix):]
            logp = torch.log_softmax(logits, dim=-1)
            total=float(logp.gather(1,token_ids[:,None]).sum().cpu())
            scores.append(total/len(token_ids) if length_norm else total)
        pred=chr(65+max(range(len(scores)),key=scores.__getitem__))
        ok=pred==gold
        hits+=int(ok)
        rows.append({"query":row["query"],"gold":gold,"predicted":pred,"correct":ok})
    if not rows:
        raise ValueError("HAE-RAE split has no questions")
    result={"benchmark":repo,"revision":revision,"subset":subset,"split":split,"length_norm":length_norm,"license":"CC BY-NC-ND 4.0; evaluation only; no redistribution","examples":len(rows),"accuracy":hits/max(1,len(rows)),"predictions":rows}
    with atomic_text_output(output) as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print(f"HAE-RAE {subset}: accuracy={result['accuracy']:.4f} ({hits}/{len(rows)}); saved {output}")
    return result
