"""Küçük model koşularının final modellerinden aynı istemlerle örnek metin üretir.

    python scripts/sample_small.py
    python scripts/sample_small.py --runs s1_hybrid s1_dense --tokens 80

Modeller önceden eğitilmiş taban modeller (SFT yok): soruya cevap vermez, metni sürdürür.
Aynı tohumla örnekleme yapılır, böylece farklar modelden gelir.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from generate import sample_token  # noqa: E402
from mergen.models.loader import load_model  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROMPTS = [
    "Türkiye'nin başkenti Ankara,",
    "Bilgisayar bilimlerinde algoritma,",
    "The main idea behind neural networks is",
    "def fibonacci(n):\n",
    "Question: What is the difference between a list and a tuple in Python?\nAnswer:",
]


@torch.no_grad()
def complete(model, tok, prompt: str, tokens: int, seed: int) -> str:
    torch.manual_seed(seed)
    ids = tok.encode(prompt).ids
    logits, cache = model.generate_step(torch.tensor([ids]))
    out = []
    for _ in range(tokens):
        nxt = sample_token(logits[0], temperature=0.8, top_k=40, top_p=0.9,
                           repetition_penalty=1.2, generated_ids=ids + out)
        if tok.id_to_token(nxt) == "<endoftext>":
            break
        out.append(nxt)
        logits, cache = model.generate_step(torch.tensor([[nxt]]), cache)
    return tok.decode(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["s1_hybrid_reg", "s1_hybrid", "s1_dense"])
    parser.add_argument("--tokens", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(ROOT / "data/processed/tokenizer_bpe_v2.json"))
    models = {}
    for run in args.runs:  # final indirilemediyse best kaydı kullanılır
        path = ROOT / f"checkpoints/{run}_final.pt"
        models[run] = load_model(path if path.exists() else ROOT / f"checkpoints/{run}_best.pt")[0]
    for prompt in PROMPTS:
        print("=" * 78)
        print(f"İSTEM: {prompt!r}")
        for run, model in models.items():
            text = complete(model, tok, prompt, args.tokens, args.seed).replace("\n", "\n    ")
            print(f"\n--- {run} ---\n    {prompt}{text}")
    print("=" * 78)


if __name__ == "__main__":
    main()
