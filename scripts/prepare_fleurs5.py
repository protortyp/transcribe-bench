#!/usr/bin/env python3
"""Prepare the reproducible 250-utterance 5-language FLEURS test manifest directly from HF Parquet."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

DEFAULT_LANGS = [
    ("en_us", "en"),
    ("de_de", "de"),
    ("fr_fr", "fr"),
    ("es_419", "es"),
    ("it_it", "it"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Download 5-language FLEURS test clips into a transcribe-bench JSONL manifest.")
    ap.add_argument("--out-dir", type=Path, default=Path("data/fleurs5"))
    ap.add_argument("--per-lang", type=int, default=50)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    total_sec = 0.0

    for cfg, iso in DEFAULT_LANGS:
        parquet_path = hf_hub_download(
            repo_id="google/fleurs",
            filename=f"{cfg}/test/0000.parquet",
            repo_type="dataset",
            revision="refs/convert/parquet",
        )
        tbl = pq.read_table(parquet_path, columns=["id", "audio", "raw_transcription", "transcription"])
        rows = tbl.slice(0, args.per_lang).to_pylist()
        for i, row in enumerate(rows):
            wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
            wav_path = args.out_dir / f"{cfg}_{i:03d}.wav"
            sf.write(str(wav_path), wav, sr)
            dur = len(wav) / sr
            total_sec += dur
            manifest.append(
                {
                    "audio_path": str(wav_path.resolve()),
                    "text": row["raw_transcription"] or row["transcription"],
                    "language": iso,
                    "fleurs_locale": cfg,
                    "duration": round(dur, 2),
                }
            )
        print(f"Prepared {cfg}: {len(rows)} utterances")

    out_manifest = args.out_dir / "manifest.jsonl"
    out_manifest.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in manifest) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest)} utterances ({total_sec / 60:.2f} min) to {out_manifest}")


if __name__ == "__main__":
    main()
