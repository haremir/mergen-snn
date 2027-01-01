"""Bir checkpoint'ten metin üretir (sıcaklık, top-k, top-p, tekrar cezası, KV cache).

    python scripts/generate.py --checkpoint checkpoints/s1_hybrid_final.pt --prompt "def fib(n):"
    python scripts/generate.py --checkpoint checkpoints/<sft>.pt --chat --prompt "Merhaba"

`sample_token` ve `generate_bpe` diğer scriptlerce (sohbet arayüzü, değerlendirme) de kullanılır.
"""

import argparse
from pathlib import Path
import sys
from typing import List, Optional

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

import torch
from tokenizers import Tokenizer

from mergen.data.chat_format import encode_prompt
from mergen.models.loader import load_model
from mergen.utils.device import device_name, get_device
from mergen.utils.logger import get_logger

# Windows konsolunda Unicode çıktı uyumluluğu
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

logger = get_logger("mergen.generate")


def sample_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
    generated_ids: Optional[List[int]] = None,
) -> int:
    """Sıcaklık, repetition_penalty, Top-k ve Top-p (nucleus) filtrelemesi ile logits üzerinden token örnekler."""
    temp = max(float(temperature), 1e-4)
    filtered_logits = logits.clone()
    if repetition_penalty != 1.0 and generated_ids:
        for tid in set(generated_ids):
            if filtered_logits[tid] > 0:
                filtered_logits[tid] /= repetition_penalty
            else:
                filtered_logits[tid] *= repetition_penalty
    filtered_logits = filtered_logits / temp

    # 1. Top-k filtreleme
    if top_k > 0:
        k = min(top_k, filtered_logits.size(-1))
        v, _ = torch.topk(filtered_logits, k)
        filtered_logits[filtered_logits < v[-1]] = -float("Inf")

    # 2. Top-p (nucleus) filtreleme
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered_logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

        # p eşiğini aşanları filtrele (ilk elemanı koru)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
        sorted_indices_to_remove[0] = False

        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        filtered_logits[indices_to_remove] = -float("Inf")

    # 3. Softmax ve multinomial örnekleme
    probs = torch.softmax(filtered_logits, dim=-1)
    if torch.isnan(probs).any() or probs.sum() == 0:
        probs = torch.ones_like(probs) / probs.size(-1)

    return torch.multinomial(probs, num_samples=1).item()


def generate_bpe(
    model: torch.nn.Module,
    prompt: str,
    tokenizer,
    device: torch.device,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
    block_size: int = 128,
    chat: bool = False,
    history=(),
    system: Optional[str] = None,
    no_repeat_ngram: int = 0,
    penalize_prompt: Optional[bool] = None,
    return_info: bool = False,
):
    """BPE ile metin üretimi: <endoftext>'te durur, v2 modelde KV cache kullanır.

    chat=True ise istem sohbet formatına sarılır ve yalnızca yanıt döner.
    """
    model.eval()
    if penalize_prompt is None:
        # Sohbette yalnız üretilen kısım cezalandırılır (taramada en iyi sonuç, bkz. HAFIZA.md, değerlendirme bölümü).
        penalize_prompt = not chat
    end_id = tokenizer.token_to_id("<endoftext>")
    if chat:
        # Yanıta yer kalsın diye bağlamın dörtte biri boş bırakılır.
        limit = getattr(model, "max_seq", block_size) * 3 // 4
        extra = {"system": system} if system else {}
        current_ids = encode_prompt(tokenizer, prompt, history=history, max_len=limit, **extra)
    else:
        current_ids = list(tokenizer.encode(prompt).ids)
    prompt_len = len(current_ids)
    cache = None
    stopped = False

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if cache is None or model.cache_length(cache) >= model.max_seq:
                # İlk adım veya bağlam doldu: son parçadan cache'i yeniden kur.
                keep = model.max_seq if cache is None else model.max_seq // 2
                inp = torch.tensor([current_ids[-keep:]], dtype=torch.long, device=device)
                cache = None
            else:
                inp = torch.tensor([current_ids[-1:]], dtype=torch.long, device=device)
            logits, cache = model.generate_step(inp, cache)
            last_logits = logits[0]

            generated = current_ids[prompt_len:]
            if no_repeat_ngram > 0 and len(generated) >= no_repeat_ngram - 1:
                # Daha önce üretilmiş bir n-gram'ı tekrar edecek token'ları yasakla.
                n = no_repeat_ngram
                tail = tuple(generated[len(generated) - n + 1:]) if n > 1 else ()
                banned = {generated[i + n - 1] for i in range(len(generated) - n + 1) if tuple(generated[i:i + n - 1]) == tail}
                if banned:
                    last_logits = last_logits.clone()
                    last_logits[list(banned)] = -float("Inf")
            next_id = sample_token(
                logits=last_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                generated_ids=current_ids if penalize_prompt else generated,
            )
            if next_id == end_id:
                stopped = True
                break
            current_ids.append(next_id)

    # Sohbette <tool_call> gibi özel tokenlar korunur (parse_tool_calls bunları arar).
    text = tokenizer.decode(current_ids[prompt_len:], skip_special_tokens=False) if chat else tokenizer.decode(current_ids)
    if return_info:
        return text, {"stopped": stopped, "new_tokens": len(current_ids) - prompt_len, "ids": current_ids[prompt_len:]}
    return text


def main():
    parser = argparse.ArgumentParser(description="Mergen metin üretimi")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint yolu")
    parser.add_argument("--tokenizer", type=str, default="data/processed/tokenizer_bpe_v2.json")
    parser.add_argument("--prompt", type=str, default=None, help="İstem (yoksa örnek istemler)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.2)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--chat", action="store_true", help="İstemi sohbet formatına sar (SFT modelleri)")
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, cpu")
    args = parser.parse_args()

    device = get_device(prefer=args.device)
    ckpt_path = Path(args.checkpoint)
    logger.info(f"Checkpoint yükleniyor: {ckpt_path.name} (Cihaz: {device_name(device)})")
    model, _ = load_model(ckpt_path, device)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    prompts = [args.prompt] if args.prompt else ["Python'da liste", "def train(", "Algoritma nedir?"]

    print("\n" + "=" * 70)
    print(f"Model: {ckpt_path.name} | Sıcaklık: {args.temperature} | Top-k: {args.top_k} | Top-p: {args.top_p}")
    print("=" * 70)
    for i, p in enumerate(prompts, 1):
        out = generate_bpe(
            model=model,
            prompt=p,
            tokenizer=tokenizer,
            device=device,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            block_size=model.max_seq,
            chat=args.chat,
        )
        print(f"\n[Örnek {i}] Girdi: {p!r}\nÇıktı:\n{out}\n" + "-" * 70)


if __name__ == "__main__":
    main()
