"""Mergen-SNN — SFT Veri Seti Hazırlama ve Formatlama Scripti.

Her örneği şu formata çevirir:
<system>{system}<endoftext><user>{user}<endoftext><assistant>{assistant}<endoftext>
(veya eski tokenizer için <|system|>... formatı)

Çıktılar:
- data/sft/sft_train.bin: uint16 dizi (num_samples, max_seq_len)
- data/sft/sft_mask.bin: uint8 kayıp maskesi (num_samples, max_seq_len - 1)
- data/sft/sft_meta.json: Özet istatistikler
"""

import argparse
import json
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

import numpy as np
from tokenizers import Tokenizer

from mergen.data.chat_format import SYSTEM_PROMPT, chat_segments, end_token_id, tool_dialogue_segments

# Windows Unicode uyumluluğu
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def encode_sample(tokenizer, item: dict):
    """Satır → (token id'leri, token başına eğitilir mi). Eğitilen: asistan segmentlerinin "<assistant>"
    işaretinden sonraki tokenları (bitiş işareti dahil). Segmentler özel işaretle başladığı için ayrı ayrı
    token'a çevirmek bütün metni çevirmekle aynı sonucu verir (test edildi)."""
    if "messages" in item:
        segments = tool_dialogue_segments(item.get("system", ""), item.get("tools") or [], item["messages"])
    else:
        segments = chat_segments(item.get("user", ""), item.get("assistant", ""),
                                 (item.get("system") or "").strip() or SYSTEM_PROMPT,
                                 [tuple(h) for h in item.get("history", [])])
    ids, trained = [], []
    for text, train in segments:
        seg = tokenizer.encode(text).ids
        ids += seg
        trained += [False] + [train] * (len(seg) - 1)
    return ids, trained


def prepare_sft_data(
    jsonl_path: Path = Path("data/sft/train.jsonl"),
    tokenizer_path: Path = None,
    output_dir: Path = Path("data/sft"),
    max_seq_len: int = 512,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    if tokenizer_path is None:
        if Path("data/processed/tokenizer_bpe_v2.json").exists():
            tokenizer_path = Path("data/processed/tokenizer_bpe_v2.json")
        else:
            tokenizer_path = Path("data/processed/tokenizer_bpe.json")

    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer bulunamadı: {tokenizer_path}")
    if not jsonl_path.exists():
        raise FileNotFoundError(f"SFT JSONL veri seti bulunamadı: {jsonl_path}")

    print(f"Tokenizer yükleniyor: {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    pad_id = tokenizer.token_to_id("<pad>")
    end_token_id(tokenizer)  # tokenizer sohbet formatını destekliyor mu?

    samples_input_ids = []
    samples_loss_masks = []

    total_tokens_all = 0
    total_assistant_tokens = 0
    truncated_count = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]

    unique = len({json.dumps(x.get("messages")) if "messages" in x else (x.get("user", "").strip(), x.get("assistant", "").strip())
                  for x in lines})
    print(f"Toplam {len(lines)} örnek işleniyor ({unique} benzersiz soru-cevap)...")
    if unique < len(lines) * 0.9:
        print(f"UYARI: satırların yalnızca %{100 * unique / len(lines):.1f}'i benzersiz; model ezberler.")

    dropped_long = 0
    for item in lines:
        ids, mask_tokens = encode_sample(tokenizer, item)
        total_tokens_all += len(ids)
        if len(ids) > max_seq_len:
            # Kırpmak belgeli örneklerde cevabı keser; örnek atılır.
            dropped_long += 1
            continue
        padded_ids = ids + [pad_id] * (max_seq_len - len(ids))
        # x = ids[:-1], y = ids[1:]: y[t] eğitilen bir token ise mask[t] = 1
        mask = [0] * (max_seq_len - 1)
        for j in range(1, len(ids)):
            if mask_tokens[j]:
                mask[j - 1] = 1
                total_assistant_tokens += 1
        samples_input_ids.append(padded_ids)
        samples_loss_masks.append(mask)
    truncated_count = dropped_long

    arr_input = np.array(samples_input_ids, dtype=np.uint16)
    arr_mask = np.array(samples_loss_masks, dtype=np.uint8)

    train_bin_path = output_dir / "sft_train.bin"
    mask_bin_path = output_dir / "sft_mask.bin"
    meta_json_path = output_dir / "sft_meta.json"

    arr_input.tofile(train_bin_path)
    arr_mask.tofile(mask_bin_path)

    meta = {
        "num_samples": len(samples_input_ids),
        "unique_samples": unique,
        "max_seq_len": max_seq_len,
        "input_bin": str(train_bin_path.name),
        "mask_bin": str(mask_bin_path.name),
        "total_tokens_raw": total_tokens_all,
        "total_assistant_supervised_tokens": total_assistant_tokens,
        "average_tokens_per_sample": round(total_tokens_all / max(len(lines), 1), 2),
        "average_assistant_tokens_per_sample": round(total_assistant_tokens / max(len(lines), 1), 2),
        "truncated_samples": truncated_count,
        "vocab_size": tokenizer.get_vocab_size(with_added_tokens=True),
    }

    with open(meta_json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("SFT VERİ SETİ HAZIRLAMA TAMAMLANDI")
    print("=" * 60)
    print(f"Toplam Örnek Sayısı          : {meta['num_samples']}")
    print(f"Maksimum Dizi Uzunluğu (Seq) : {meta['max_seq_len']}")
    print(f"Toplam Ham Token             : {meta['total_tokens_raw']}")
    print(f"Süpervize Edilen Token (Asst): {meta['total_assistant_supervised_tokens']}")
    print(f"Ortalama Token / Örnek       : {meta['average_tokens_per_sample']}")
    print(f"Atılan (uzun) Örnek          : {meta['truncated_samples']}")
    print(f"Kaydedilen Dosyalar          : {train_bin_path}, {mask_bin_path}, {meta_json_path}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Mergen-SNN SFT Veri Seti Hazırlama")
    parser.add_argument("--jsonl", type=str, default="data/sft/train.jsonl", help="Girdi train.jsonl yolu")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer yolu")
    parser.add_argument("--output_dir", type=str, default="data/sft", help="Çıktı dizini")
    parser.add_argument("--max_seq_len", type=int, default=512, help="Maksimum dizi uzunluğu")
    args = parser.parse_args()

    tok_path = Path(args.tokenizer) if args.tokenizer else None
    prepare_sft_data(
        jsonl_path=Path(args.jsonl),
        tokenizer_path=tok_path,
        output_dir=Path(args.output_dir),
        max_seq_len=args.max_seq_len,
    )


if __name__ == "__main__":
    main()
