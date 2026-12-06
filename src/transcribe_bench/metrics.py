from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer

_NON_WORD_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class UtteranceResult:
    audio_path: str
    reference: str
    hypothesis: str
    audio_seconds: float
    elapsed_seconds: float
    language: str = ""


@dataclass(frozen=True)
class BenchmarkSummary:
    provider: str
    model: str
    utterances: int
    total_audio_seconds: float
    total_elapsed_seconds: float
    wer: float
    cer: float
    rtf: float
    seconds_per_audio_hour: float
    cost_usd_per_hour: float


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = _NON_WORD_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def compute_summary(
    provider: str,
    model: str,
    results: Sequence[UtteranceResult],
    cost_usd_per_hour: float = 0.0,
) -> BenchmarkSummary:
    if not results:
        raise ValueError("Cannot compute summary on an empty result list.")

    refs = [normalize_text(r.reference) for r in results]
    hyps = [normalize_text(r.hypothesis) for r in results]
    total_audio = sum(r.audio_seconds for r in results)
    total_elapsed = sum(r.elapsed_seconds for r in results)
    rtf = total_elapsed / total_audio if total_audio > 0 else 0.0
    sec_per_hour = rtf * 3600.0

    non_empty = [(ref, hyp) for ref, hyp in zip(refs, hyps) if ref]
    if non_empty:
        r_list, h_list = zip(*non_empty)
        wer_val = float(jiwer_wer(list(r_list), list(h_list)))
        cer_val = float(jiwer_cer(list(r_list), list(h_list)))
    else:
        wer_val, cer_val = 0.0, 0.0

    return BenchmarkSummary(
        provider=provider,
        model=model,
        utterances=len(results),
        total_audio_seconds=round(total_audio, 2),
        total_elapsed_seconds=round(total_elapsed, 3),
        wer=round(wer_val, 4),
        cer=round(cer_val, 4),
        rtf=round(rtf, 5),
        seconds_per_audio_hour=round(sec_per_hour, 2),
        cost_usd_per_hour=float(cost_usd_per_hour),
    )
