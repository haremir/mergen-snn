"""Ön eğitim verisi v4: lisansı temiz açık kaynaklardan 5B token.

Her kaynak kendi ikili dosyasına (uint16) yazılır ve kaldığı yerden devam eder:
parquet dosyaları HfFileSystem ile yalnız gereken sütunlar okunarak akıtılır, durum
her satır grubundan sonra kaydedilir. Sonra `mix` adımı kaynakları blok blok karıştırıp
tek eğitim dosyası ve kaynak başına doğrulama dosyaları üretir.

Taban model (K40) için eklenen `rc_*` kaynakları yerel okuma-anlama setlerini
(`data/raw/rc/`) RAFT biçimli metne çevirir (bkz. `reading_comprehension.py`).
"""

from __future__ import annotations

import hashlib
import html
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np

from mergen.data.reading_comprehension import build_texts

EOT = "<endoftext>"
VAL_PER_MILLE = 5          # belgelerin %0,5'i doğrulamaya
VAL_CAP = 2_000_000        # kaynak başına en çok doğrulama token'ı
BLOCK = 65_536             # karıştırma blok boyu (token)

PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0"}
CODE_LANGS = {"Python", "JavaScript", "TypeScript", "Java", "C", "C++", "C#", "GO", "Rust",
              "Shell", "SQL", "Markdown", "Ruby", "PHP", "Scala", "Lua", "Julia", "Haskell"}
SE_SITES = [  # önce küçük CS siteleri, kalan kota Stack Overflow'dan
    "cs.stackexchange.com", "cstheory.stackexchange.com", "softwareengineering.stackexchange.com",
    "codereview.stackexchange.com", "unix.stackexchange.com", "superuser.com", "askubuntu.com",
    "serverfault.com", "dba.stackexchange.com", "security.stackexchange.com",
    "datascience.stackexchange.com", "ai.stackexchange.com", "networkengineering.stackexchange.com",
    "retrocomputing.stackexchange.com", "Stackoverflow.com",
]

_BAD_CHARS = re.compile(r"[^\t\n\r\x20-\x7e\xa0-\U0010ffff]")
_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi",
                            "ﬄ": "ffl", "\xa0": " "})
_PRE = re.compile(r"<pre[^>]*>\s*<code[^>]*>(.*?)</code>\s*</pre>", re.S)
_CODE = re.compile(r"<code>(.*?)</code>", re.S)
_TAG = re.compile(r"<[^>]+>")


def clean_text(text: str) -> str:
    """Ligatürleri ve bölünmez boşluğu düzelt, kontrol karakterlerini at."""
    return _BAD_CHARS.sub("", text.translate(_LIGATURES)).strip()


def html_to_text(s: str) -> str:
    """Stack Exchange HTML'ini düz metne çevir; kod blokları ``` ile korunur."""
    s = _PRE.sub(lambda m: "\n```\n" + m.group(1).strip("\n") + "\n```\n", s)
    s = _CODE.sub(lambda m: "`" + m.group(1) + "`", s)
    s = re.sub(r"<br\s*/?>|</p>|</li>|</h\d>", "\n", s)
    s = re.sub(r"<li>", "- ", s)
    s = html.unescape(_TAG.sub("", s))
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def is_val(text: str) -> bool:
    """Belge içeriğine bağlı, her çalıştırmada aynı doğrulama ayrımı."""
    h = int(hashlib.md5(text[:500].encode("utf-8", "ignore")).hexdigest()[:8], 16)
    return h % 1000 < VAL_PER_MILLE


# --- satır → metin dönüştürücüleri -------------------------------------------------

def row_text(row: dict) -> Optional[str]:
    t = row.get("text") or ""
    return t if len(t) >= 200 else None


def row_wiki(row: dict) -> Optional[str]:
    t = row.get("text") or ""
    return f"{row.get('title', '')}\n\n{t}" if len(t) >= 300 else None


def row_code(row: dict) -> Optional[str]:
    if row.get("license") not in PERMISSIVE or row.get("language") not in CODE_LANGS:
        return None
    code = row.get("code") or ""
    head = code[:400].lower()
    if not 100 <= len(code) <= 100_000 or "auto-generated" in head or "do not edit" in head:
        return None
    return code


def row_stackexchange(row: dict) -> Optional[str]:
    answers = row.get("answers") or []
    good = sorted((a for a in answers if a.get("pm_score", 0) >= 2),
                  key=lambda a: (a.get("selected", False), a.get("pm_score", 0)), reverse=True)
    if not good:
        return None
    parts = ["Question:\n" + html_to_text(row.get("question") or "")]
    parts += ["Answer:\n" + html_to_text(a["text"]) for a in good[:2]]
    return "\n\n".join(parts)


def row_arxiv(row: dict) -> Optional[str]:
    cats = row.get("categories") or []
    cats = " ".join(cats if isinstance(cats, list) else [cats]).split()
    if not any(c.startswith("cs.") for c in cats):
        return None
    abstract = " ".join((row.get("abstract") or "").split())
    return f"{' '.join((row.get('title') or '').split())}\n\n{abstract}" if len(abstract) >= 200 else None


COSMO_QUOTAS = {"stanford": 60_000_000, "auto_math_text": 40_000_000, "stories": 50_000_000,
                "wikihow": 25_000_000, "openstax": 15_000_000, "khanacademy": 10_000_000}


def row_gen(row: dict) -> Optional[str]:
    """Üretim kaydı → metin: hazır metin (tr_rc) veya araç diyaloğu (chat_format biçimi)."""
    if row.get("text"):
        return row["text"]
    if row.get("messages"):
        from mergen.data.chat_format import render_tool_dialogue
        return render_tool_dialogue(row.get("system", ""), row.get("tools") or [], row["messages"])
    return None


@dataclass
class Source:
    name: str
    quota: int
    license: str
    repo: str = ""
    prefixes: list = field(default_factory=list)
    columns: Optional[list] = None
    row_fn: Callable[[dict], Optional[str]] = row_text
    shuffle_files: bool = True
    kind: str = "parquet"         # parquet | local | rc (yerel parquet) | ordered (sıralı jsonl, ICP) | gen (data/gen)
    unit_fn: Optional[Callable[[list, str], list]] = None   # rc: (satırlar, tohum) -> metinler


SOURCES = {s.name: s for s in [
    Source("fineweb_edu", 1_600_000_000, "ODC-By 1.0", "HuggingFaceFW/fineweb-edu", ["sample/10BT/"], ["text"]),
    Source("fineweb2_tr", 950_000_000, "ODC-By 1.0", "epfml/FineWeb2-HQ", ["tur_Latn/"], ["text"]),
    Source("wiki_tr", 150_000_000, "CC BY-SA 4.0", "wikimedia/wikipedia", ["20231101.tr/"], ["title", "text"], row_wiki),
    Source("wiki_en", 450_000_000, "CC BY-SA 4.0", "wikimedia/wikipedia", ["20231101.en/"], ["title", "text"], row_wiki),
    Source("code", 1_250_000_000, "Dosya başına izin verici (MIT, Apache-2.0, BSD, ISC, Unlicense, CC0)",
           "codeparrot/github-code-clean", ["data/"], ["code", "language", "license"], row_code),
    Source("stackexchange", 450_000_000, "CC BY-SA 4.0", "HuggingFaceH4/stack-exchange-preferences",
           [f"data/{s}/" for s in SE_SITES], ["question", "answers"], row_stackexchange, shuffle_files=False),
    Source("arxiv_cs", 100_000_000, "CC0 (arXiv üst verisi)", "gfissore/arxiv-abstracts-2021", [""],
           ["title", "abstract", "categories"], row_arxiv, shuffle_files=False),
    Source("local_cs", 50_000_000, "Kaynak bazında DATA_SOURCES.md", kind="local"),
    # Okuma-anlama (K40). Kotalar üst sınır; setler kotadan önce biter.
    Source("rc_squad", 200_000_000, "CC BY-SA 4.0", "data/raw/rc/squad_v2", kind="rc",
           unit_fn=lambda rows, seed: build_texts("squad", rows, seed)),
    Source("rc_hotpot", 200_000_000, "CC BY-SA 4.0", "data/raw/rc/hotpot_qa/distractor", kind="rc",
           unit_fn=lambda rows, seed: build_texts("hotpot", rows, seed)),
    Source("rc_drop", 100_000_000, "CC BY-SA 4.0", "data/raw/rc/drop", kind="rc",
           unit_fn=lambda rows, seed: build_texts("drop", rows, seed)),
    Source("rc_boolq", 50_000_000, "CC BY-SA 3.0", "data/raw/rc/boolq", kind="rc",
           unit_fn=lambda rows, seed: build_texts("boolq", rows, seed)),
    # Cosmopedia (K40): Mixtral-8x7B-Instruct-v0.1 (Apache-2.0) ile üretilmiş ders kitabı/öykü; alt küme başına kota.
    # web_samples_v1/v2 (71 GB) alınmaz: konu dağılımı web'e benzer, FineWeb-Edu zaten var.
    *[Source(f"cosmo_{sub}", quota, "Apache-2.0 (Mixtral-8x7B-Instruct-v0.1 üretimi)", "HuggingFaceTB/cosmopedia",
             [f"data/{sub}/"], ["text"]) for sub, quota in COSMO_QUOTAS.items()],
    # ICP sıralı Vikipedi (K40, `icp.py`; önce build_pretrain_v4.py --prepare-icp).
    Source("wiki_icp_en", 150_000_000, "CC BY-SA 4.0", "data/raw/wiki_icp/en.ordered.jsonl", kind="ordered", row_fn=row_wiki),
    Source("wiki_icp_tr", 50_000_000, "CC BY-SA 4.0", "data/raw/wiki_icp/tr.ordered.jsonl", kind="ordered", row_fn=row_wiki),
    # DeepSeek üretimi (K42, K43): Türkçe pasajlı soru-cevap ve araç çağırma.
    Source("gen_tr_rc", 10_000_000, "DeepSeek API şartları 4.2 + CC BY-SA 4.0 (Vikipedi pasajı)", kind="gen",
           prefixes=["data/gen/tr_rc.jsonl"], row_fn=row_gen),
    Source("gen_tools", 10_000_000, "DeepSeek API şartları 4.2 (deepseek-flash, MIT)", kind="gen",
           prefixes=["data/gen/tool_call.jsonl", "data/gen/tool_call_synth.jsonl"], row_fn=row_gen),
]}

# Taban model karışımı (K40, K45; token). Taban model dil, okuma-anlama, akıl yürütme ve araç çağırma
# öğrenir; alan bilgisi (arXiv CS, yerel CS belgeleri) LoRA parçasına kalır. Kod yalnız yapı/JSON ve
# akıl yürütme için az tutulur. Kaynak bulunduğu klasörden okunur; "repeat" > 1 küçük kaynakları
# tekrar eder. Kaynakta yeterli token yoksa olan kadarı alınır.
BASE_DIRS = ["data/processed/base", "data/processed/rc", "data/processed/v4"]
BASE_MIX = {
    "fineweb_edu": 600_000_000, "fineweb2_tr": 500_000_000, "code": 120_000_000,
    **{f"cosmo_{s}": q for s, q in COSMO_QUOTAS.items()},
    "wiki_icp_en": 150_000_000, "wiki_icp_tr": 50_000_000,
    "rc_squad": None, "rc_hotpot": None, "rc_drop": None, "rc_boolq": None,   # None = hepsi
    "stackexchange": 40_000_000,
}
BASE_REPEAT = {"gen_tr_rc": 2, "gen_tools": 3}
VAL_TOKENS = 4_000_000   # taban doğrulama seti büyüklüğü (token)
VAL_CHUNK = 4096         # doğrulama parça boyu = eğitim bağlamı
VAL_STANDIN = {"wiki_icp_en": "wiki_en", "wiki_icp_tr": "wiki_tr"}   # ICP'nin val'i yok; aynı dağılım


def list_files(src: Source, api=None) -> list[str]:
    """Kaynağın parquet/jsonl dosyaları; önek sırası korunur, içleri sabit tohumla karıştırılır."""
    if src.kind == "rc":
        return sorted(str(p) for p in Path(src.repo).rglob("*.parquet") if "validation" not in p.name)
    if src.kind in ("ordered", "gen"):
        return [p for p in src.prefixes if Path(p).exists()] if src.kind == "gen" else [src.repo]
    if src.kind == "local":
        root = Path("data/raw/cs_corpus")
        return sorted(str(p) for p in root.rglob("*")
                      if p.suffix in {".txt", ".md"} and "low_quality" not in p.name)
    from huggingface_hub import HfApi
    api = api or HfApi()
    out = []
    for prefix in src.prefixes:
        files = sorted(f.path for f in api.list_repo_tree(src.repo, repo_type="dataset",
                                                          path_in_repo=prefix.rstrip("/") or None,
                                                          recursive=True)
                       if hasattr(f, "size") and f.path.endswith((".parquet", ".jsonl", ".json", ".jsonl.gz")))
        if src.shuffle_files:
            random.Random(f"{src.name}:{prefix}").shuffle(files)
        out += files
    return out


def iter_units(src: Source, path: str, start_unit: int, fs=None) -> Iterator[tuple[int, list[str]]]:
    """Dosyayı birimler hâlinde (parquet satır grubu / 2.000 satır) okuyup metin listeleri verir."""
    if src.kind == "rc":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for g in range(start_unit, pf.num_row_groups):
            yield g, src.unit_fn(pf.read_row_group(g).to_pylist(), f"{src.name}:{Path(path).name}:{g}")
        return
    if src.kind in ("ordered", "gen"):
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        for unit, i in enumerate(range(0, len(rows), 2000)):
            if unit >= start_unit:
                yield unit, [t for t in map(src.row_fn, rows[i:i + 2000]) if t]
        return
    if src.kind == "local":
        if start_unit == 0:
            t = Path(path).read_text(encoding="utf-8", errors="ignore")
            yield 0, [t] if len(t) >= 200 else []
        return
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        with fs.open(f"datasets/{src.repo}/{path}", "rb") as fh:
            pf = pq.ParquetFile(fh)
            cols = [c for c in (src.columns or []) if c in pf.schema_arrow.names] or None
            for g in range(start_unit, pf.num_row_groups):
                rows = pf.read_row_group(g, columns=cols).to_pylist()
                yield g, [t for t in map(src.row_fn, rows) if t]
        return
    import gzip
    with fs.open(f"datasets/{src.repo}/{path}", "rb") as fh:
        stream = gzip.open(fh, "rt", encoding="utf-8") if path.endswith(".gz") else \
            (line.decode("utf-8", "ignore") for line in fh)
        unit, batch = 0, []
        for line in stream:
            line = line.strip()
            if not line:
                continue
            batch.append(json.loads(line))
            if len(batch) == 2000:
                if unit >= start_unit:
                    yield unit, [t for t in map(src.row_fn, batch) if t]
                unit, batch = unit + 1, []
        if batch and unit >= start_unit:
            yield unit, [t for t in map(src.row_fn, batch) if t]


class SourceWriter:
    """Kaynak başına train/val ikili dosyaları ve devam durumu."""

    def __init__(self, out_dir: Path, name: str, quota: int):
        self.dir = out_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name, self.quota = name, quota
        self.state_path = self.dir / f"{name}.state.json"
        self.state = {"file_idx": 0, "unit": 0, "train": 0, "val": 0, "docs": 0, "done": False}
        if self.state_path.exists():
            self.state.update(json.loads(self.state_path.read_text()))
            self._truncate()

    def path(self, split: str) -> Path:
        return self.dir / f"{self.name}.{split}.bin"

    def _truncate(self):
        """Durumdan sonra yarım kalan yazımı kes (çökme anında dosya durumdan uzun olabilir)."""
        for split in ("train", "val"):
            p = self.path(split)
            if p.exists() and p.stat().st_size > self.state[split] * 2:
                with open(p, "r+b") as f:
                    f.truncate(self.state[split] * 2)

    def remaining(self) -> int:
        return max(self.quota - self.state["train"], 0)

    def write(self, docs: list[list[int]], vals: list[bool]):
        train, val = [], []
        for ids, v in zip(docs, vals):
            if v and self.state["val"] + len(val) + len(ids) <= VAL_CAP:
                val.extend(ids)
            else:
                room = self.remaining() - len(train)
                if room <= 0:
                    break
                train.extend(ids[:room])
            self.state["docs"] += 1
        for split, buf in (("train", train), ("val", val)):
            if buf:
                with open(self.path(split), "ab") as f:
                    np.asarray(buf, dtype=np.uint16).tofile(f)
                self.state[split] += len(buf)

    def checkpoint(self, file_idx: int, unit: int, done: bool = False):
        self.state.update(file_idx=file_idx, unit=unit, done=done)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        tmp.replace(self.state_path)


def collect(src: Source, out_dir: Path, tokenizer, scale: float = 1.0, log=print, fs=None, files=None):
    """Bir kaynağı kotası dolana ya da dosyaları bitene kadar topla; kaldığı yerden devam eder."""
    quota = int(src.quota * scale)
    w = SourceWriter(out_dir, src.name, quota)
    if w.state["done"] or w.remaining() == 0:
        log(f"{src.name}: zaten tamam ({w.state['train']:,} token)")
        return w.state
    eot = tokenizer.token_to_id(EOT)
    files = files if files is not None else list_files(src)
    if fs is None and src.kind == "parquet":
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
    for fi in range(w.state["file_idx"], len(files)):
        start = w.state["unit"] if fi == w.state["file_idx"] else 0
        for unit, texts in iter_units(src, files[fi], start, fs):
            texts = [clean_text(t) for t in texts]
            texts = [t for t in texts if t]
            if texts:
                enc = tokenizer.encode_batch(texts, add_special_tokens=False)
                w.write([e.ids + [eot] for e in enc], [is_val(t) for t in texts])
            w.checkpoint(fi, unit + 1)
            if w.remaining() == 0:
                w.checkpoint(fi, unit + 1, done=True)
                log(f"{src.name}: kota doldu {w.state['train']:,} token, {w.state['docs']:,} belge")
                return w.state
        w.checkpoint(fi + 1, 0)
        log(f"{src.name}: dosya {fi + 1}/{len(files)} | {w.state['train']:,}/{quota:,} token")
    w.checkpoint(len(files), 0, done=True)
    log(f"{src.name}: dosyalar bitti, kota dolmadı: {w.state['train']:,}/{quota:,}")
    return w.state


def mix(out_dir: Path, train_out: Path, val_out: Path, seed: int = 20261215, log=print) -> dict:
    """Kaynakları BLOCK'luk parçalarla karıştırıp tek eğitim dosyası, birleşik ve kaynak başına val üret."""
    blocks, manifest = [], {"sources": {}, "block": BLOCK, "seed": seed}
    for name, src in SOURCES.items():
        p = out_dir / f"{name}.train.bin"
        if not p.exists():
            continue
        n = p.stat().st_size // 2
        blocks += [(name, i) for i in range(0, n, BLOCK)]
        vp = out_dir / f"{name}.val.bin"
        manifest["sources"][name] = {"train_tokens": n, "val_tokens": vp.stat().st_size // 2 if vp.exists() else 0,
                                     "license": src.license, "repo": src.repo}
    random.Random(seed).shuffle(blocks)
    maps = {n: np.memmap(out_dir / f"{n}.train.bin", dtype=np.uint16, mode="r") for n in manifest["sources"]}
    with open(train_out, "wb") as f:
        for k, (name, i) in enumerate(blocks):
            maps[name][i:i + BLOCK].tofile(f)
            if k % 20_000 == 0:
                log(f"karıştırma {k:,}/{len(blocks):,} blok")
    with open(val_out, "wb") as f:
        for name in manifest["sources"]:
            vp = out_dir / f"{name}.val.bin"
            if vp.exists():
                f.write(vp.read_bytes())
    total = sum(s["train_tokens"] for s in manifest["sources"].values())
    manifest["train_tokens"] = total
    for s in manifest["sources"].values():
        s["share"] = round(s["train_tokens"] / max(total, 1), 4)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def mix_base(train_out: Path, val_out: Path, dirs=BASE_DIRS, recipe=BASE_MIX, repeat=BASE_REPEAT,
             seed: int = 20261226, log=print, val_tokens: int = VAL_TOKENS) -> dict:
    """Taban model karışımı: kaynak başına tarif kadar rastgele blok (+ tekrarlanan küçük kaynaklar)."""
    rng = random.Random(seed)
    want = {**recipe, **{n: None for n in repeat}}
    blocks, manifest = [], {"sources": {}, "block": BLOCK, "seed": seed}
    for name, quota in want.items():
        found = [Path(d) for d in dirs if (Path(d) / f"{name}.train.bin").exists()]
        if not found:
            log(f"karışım: {name} yok, atlandı")
            continue
        path = found[0] / f"{name}.train.bin"
        n = path.stat().st_size // 2
        own = [(str(path), i) for i in range(0, n, BLOCK)]
        rng.shuffle(own)
        if quota is not None:
            own = own[:max(1, -(-quota // BLOCK))]
        own = own * repeat.get(name, 1)
        blocks += own
        vp = path.with_name(f"{name}.val.bin")
        taken = sum(min(BLOCK, n - i) for _, i in own)
        manifest["sources"][name] = {"train_tokens": taken, "available": n, "repeat": repeat.get(name, 1),
                                     "val_tokens": vp.stat().st_size // 2 if vp.exists() else 0,
                                     "license": SOURCES[name].license, "dir": str(found[0])}
    rng.shuffle(blocks)
    maps = {}
    with open(train_out, "wb") as f:
        for k, (p, i) in enumerate(blocks):
            if p not in maps:
                maps[p] = np.memmap(p, dtype=np.uint16, mode="r")
            maps[p][i:i + BLOCK].tofile(f)
            if k % 5_000 == 0:
                log(f"karıştırma {k:,}/{len(blocks):,} blok")
    total = sum(s["train_tokens"] for s in manifest["sources"].values())
    manifest["train_tokens"] = total
    for s in manifest["sources"].values():
        s["share"] = round(s["train_tokens"] / max(total, 1), 4)
    # Doğrulama: kaynak başına eğitimdeki payıyla orantılı, VAL_CHUNK'lık rastgele parçalar, karıştırılmış.
    # Doğrulama çoğu zaman dosyanın yalnız başını okuduğu için (val_max_steps) parçalar sırayla değil
    # karışık yazılır; böylece kısa ölçüm de bütün karışımı temsil eder.
    chunks = []
    for name, src in manifest["sources"].items():
        vp = next((Path(d) / f"{n}.val.bin" for n in (name, VAL_STANDIN.get(name)) if n
                   for d in [src["dir"], *dirs] if (Path(d) / f"{n}.val.bin").exists()), None)
        n_val = vp.stat().st_size // 2 // VAL_CHUNK if vp else 0
        want = max(1, round(src["share"] * val_tokens / VAL_CHUNK))
        picked = rng.sample(range(n_val), min(want, n_val))
        chunks += [(str(vp), i * VAL_CHUNK) for i in picked]
        src["val_tokens"] = len(picked) * VAL_CHUNK
        src["val_from"] = vp.stem.removesuffix(".val") if vp else None
    rng.shuffle(chunks)
    with open(val_out, "wb") as f:
        for path, i in chunks:
            if path not in maps:
                maps[path] = np.memmap(path, dtype=np.uint16, mode="r")
            maps[path][i:i + VAL_CHUNK].tofile(f)
    manifest["val_tokens"] = len(chunks) * VAL_CHUNK
    Path(train_out).with_suffix(".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


VAL_DOMAINS = {"tr": ["fineweb2_tr", "wiki_tr"], "en": ["fineweb_edu", "wiki_en", "arxiv_cs"],
               "code": ["code"], "qa": ["stackexchange"],
               "rc": ["rc_squad", "rc_hotpot", "rc_drop", "rc_boolq"]}


def build_domain_val(out_dir: Path, dest: Path, cap: int = 1_000_000) -> dict:
    """Kaynak başına val dosyalarından alan başına (tr/en/kod/soru-cevap) en çok `cap` token'lık sabit set."""
    dest.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for domain, names in VAL_DOMAINS.items():
        parts = [np.fromfile(out_dir / f"{n}.val.bin", dtype=np.uint16)
                 for n in names if (out_dir / f"{n}.val.bin").exists()]
        per = cap // max(len(parts), 1)
        data = np.concatenate([p[:per] for p in parts]) if parts else np.zeros(0, np.uint16)
        data.tofile(dest / f"{domain}.bin")
        sizes[domain] = int(len(data))
    return sizes
