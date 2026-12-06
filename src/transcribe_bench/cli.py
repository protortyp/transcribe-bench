from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import soundfile as sf

from .metrics import UtteranceResult, compute_summary
from .providers import (
    AzureMAITranscribeProvider,
    FasterWhisperProvider,
    OnnxAsrProvider,
    OpenRouterMAITranscribeProvider,
    TranscribeOptions,
)


def load_keywords(path: Path | None) -> tuple[str, ...]:
    if path is None:
        return ()
    return tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def make_provider(args: argparse.Namespace):
    if args.provider == "openrouter":
        return OpenRouterMAITranscribeProvider(model=args.model or "microsoft/mai-transcribe-2.5")
    if args.provider == "azure":
        return AzureMAITranscribeProvider(model=args.model or "MAI-Transcribe-2.5")
    if args.provider == "onnx-asr":
        return OnnxAsrProvider(model=args.model or "nemo-parakeet-tdt-0.6b-v3")
    if args.provider == "faster-whisper":
        return FasterWhisperProvider(
            model=args.model or "large-v3-turbo",
            device=args.device,
            compute_type=args.compute_type,
        )
    raise ValueError(f"Unknown provider: {args.provider}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transcribe-bench",
        description="Compare MAI-Transcribe-2.5 (OpenRouter / Azure) vs. local $0/hr open-weight ASR.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("transcribe", "eval"):
        sp = sub.add_parser(name)
        sp.add_argument(
            "--provider",
            required=True,
            choices=["openrouter", "azure", "onnx-asr", "faster-whisper"],
        )
        sp.add_argument("--model", default=None, help="Override default model ID for the provider.")
        sp.add_argument("--language", default=None, help="Optional language code (e.g. en, de, en-US).")
        sp.add_argument("--keywords-file", type=Path, default=None, help="Newline-delimited bias keywords (up to 10,000 for MAI-Transcribe-2.5).")
        sp.add_argument("--diarize", action="store_true", help="Enable speaker diarization (OpenRouter/Azure).")
        sp.add_argument("--style", default=None, help="Optional MAI transcribeStyle (e.g. clean, verbatim).")
        sp.add_argument("--device", default="cuda", help="Device for faster-whisper (cuda or cpu).")
        sp.add_argument("--compute-type", default="float16", help="CTranslate2 compute type for faster-whisper.")
        if name == "transcribe":
            sp.add_argument("--audio", type=Path, required=True, help="Audio file path (.wav/.flac/.mp3).")
            sp.add_argument("--json", action="store_true", help="Emit JSON output.")
        else:
            sp.add_argument("--manifest", type=Path, required=True, help="JSONL manifest with audio_path, text, and optional language.")
            sp.add_argument("--output", type=Path, default=None, help="Write full JSON summary to path.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    provider = make_provider(args)
    opts = TranscribeOptions(
        language=args.language,
        diarize=args.diarize,
        keywords=load_keywords(args.keywords_file),
        transcribe_style=args.style,
    )

    if args.cmd == "transcribe":
        out = provider.transcribe(args.audio, options=opts)
        if args.json:
            print(json.dumps({"text": out.text, "elapsed_seconds": round(out.elapsed_seconds, 3), "segments": out.segments}, indent=2))
        else:
            print(out.text)
        return 0

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    results: list[UtteranceResult] = []
    for row in rows:
        audio_path = Path(row["audio_path"])
        info = sf.info(str(audio_path))
        lang = row.get("language") or opts.language
        row_opts = TranscribeOptions(
            language=lang,
            diarize=opts.diarize,
            keywords=opts.keywords,
            transcribe_style=opts.transcribe_style,
        )
        out = provider.transcribe(audio_path, options=row_opts)
        results.append(
            UtteranceResult(
                audio_path=str(audio_path),
                reference=row["text"],
                hypothesis=out.text,
                audio_seconds=float(info.duration),
                elapsed_seconds=float(out.elapsed_seconds),
                language=lang or "",
            )
        )

    summary = compute_summary(
        provider=provider.name,
        model=provider.model,
        results=results,
        cost_usd_per_hour=provider.cost_usd_per_hour,
    )
    payload = asdict(summary)
    print(json.dumps(payload, indent=2))
    if args.output:
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
