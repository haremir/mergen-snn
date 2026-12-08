"""Mergen-SNN — Gradio Tabanlı Chat UI (hibrit modeller).

Kullanım:  python scripts/chat_ui.py [--checkpoint yol]
Her yanıtın altında süre, token sayısı ve hız gösterilir.
"""

import argparse
from pathlib import Path
import sys
import time

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))
sys.path.insert(0, str(repo_root / "scripts"))

from tokenizers import Tokenizer

from generate import generate_bpe
from mergen.models.loader import load_hybrid

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TOKENIZER_PATH = repo_root / "data/processed/tokenizer_bpe_v2.json"
STATS_MARK = "\n\n---\n⏱️ "
CANDIDATES = ("stage9b_hybrid_100m_sft.pt", "stage8_hybrid_100m_sft.pt")


def find_checkpoint() -> Path:
    for name in CANDIDATES:
        path = repo_root / "checkpoints" / name
        if path.exists():
            return path
    raise FileNotFoundError(f"checkpoints/ altında şunlardan biri yok: {', '.join(CANDIDATES)}")


def main():
    parser = argparse.ArgumentParser(description="Mergen-SNN sohbet arayüzü")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    import gradio as gr
    import gradio_client.utils as client_utils

    # gradio 4.44 + yeni pydantic: şemadaki bool değerler arayüzü çökertiyor.
    original = client_utils._json_schema_to_python_type
    client_utils._json_schema_to_python_type = (
        lambda schema, defs=None: "Any" if isinstance(schema, bool) else original(schema, defs)
    )

    path = args.checkpoint or find_checkpoint()
    print(f"Model yükleniyor: {path}")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    model, _ = load_hybrid(path)
    print(f"Model hazır: {sum(p.numel() for p in model.parameters()):,} parametre")

    def respond(message: str, history=None) -> str:
        if not message or not message.strip():
            return "Lütfen bir soru veya komut girin."
        start = time.time()
        turns = [(u, a.split(STATS_MARK)[0]) for u, a in (history or []) if u and a]
        answer = generate_bpe(
            model, message, tokenizer, device="cpu",
            max_new_tokens=1024, temperature=0.7, block_size=model.max_seq, chat=True, history=turns,
        ).strip()
        elapsed = time.time() - start
        count = len(tokenizer.encode(answer).ids)
        return f"{answer or '(Boş yanıt)'}{STATS_MARK}{elapsed:.1f}s | 🔢 {count} token | {count / max(elapsed, 1e-6):.1f} token/s"

    gr.ChatInterface(
        fn=respond,
        title="Mergen-SNN Chat",
        description=f"Model: {path.name}",
        examples=["Merhaba", "Python'da liste nedir?", "def train("],
    ).launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
