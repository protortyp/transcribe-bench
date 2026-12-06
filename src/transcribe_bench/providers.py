from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

MAX_MAI_KEYWORDS = 10_000


@dataclass(frozen=True)
class TranscribeOptions:
    language: str | None = None
    diarize: bool = False
    keywords: tuple[str, ...] = ()
    transcribe_style: str | None = None


@dataclass(frozen=True)
class TranscriptOutput:
    text: str
    elapsed_seconds: float
    segments: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] | None = None


def build_openrouter_form_fields(
    model: str,
    options: TranscribeOptions,
) -> dict[str, str]:
    """Build multipart form fields for OpenRouter /api/v1/audio/transcriptions."""
    fields: dict[str, str] = {
        "model": model,
        "response_format": "verbose_json",
    }
    if options.language:
        fields["language"] = options.language

    azure_opts: dict[str, Any] = {}
    if options.diarize:
        azure_opts["diarization"] = {"enabled": True}
    if options.keywords:
        cleaned = [k.strip() for k in options.keywords if k.strip()][:MAX_MAI_KEYWORDS]
        if cleaned:
            azure_opts["phraseList"] = {"phrases": cleaned}
    if options.transcribe_style:
        azure_opts["enhancedMode"] = {
            "modelOptions": {"transcribeStyle": options.transcribe_style}
        }
    if azure_opts:
        fields["provider"] = json.dumps({"options": {"azure": azure_opts}})
    return fields


def build_azure_fast_definition(
    model: str,
    options: TranscribeOptions,
) -> dict[str, Any]:
    """Build the `definition` JSON payload for Azure Speech Fast Transcription."""
    enhanced: dict[str, Any] = {"enabled": True, "model": model}
    if options.transcribe_style:
        enhanced["modelOptions"] = {"transcribeStyle": options.transcribe_style}

    definition: dict[str, Any] = {"enhancedMode": enhanced}
    if options.language:
        definition["locales"] = [options.language]
    if options.diarize:
        definition["diarization"] = {"enabled": True}
    if options.keywords:
        cleaned = [k.strip() for k in options.keywords if k.strip()][:MAX_MAI_KEYWORDS]
        if cleaned:
            definition["phraseList"] = {"phrases": cleaned}
    return definition


class OpenRouterMAITranscribeProvider:
    """OpenRouter client for microsoft/mai-transcribe-2.5 ($0.10/hr)."""

    name = "openrouter"
    cost_usd_per_hour = 0.10

    def __init__(
        self,
        model: str = "microsoft/mai-transcribe-2.5",
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def transcribe(
        self,
        audio_path: str | Path,
        options: TranscribeOptions | None = None,
    ) -> TranscriptOutput:
        if not self.api_key:
            raise RuntimeError("Set OPENROUTER_API_KEY or pass api_key= to use OpenRouter.")
        opts = options or TranscribeOptions()
        path = Path(audio_path)
        fields = build_openrouter_form_fields(self.model, opts)

        t0 = time.perf_counter()
        with path.open("rb") as f:
            resp = httpx.post(
                f"{self.base_url}/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                data=fields,
                files={"file": (path.name, f, "audio/wav")},
                timeout=self.timeout,
            )
        elapsed = time.perf_counter() - t0
        resp.raise_for_status()
        payload = resp.json()
        return TranscriptOutput(
            text=(payload.get("text") or "").strip(),
            elapsed_seconds=elapsed,
            segments=list(payload.get("segments") or []),
            raw=payload,
        )


class AzureMAITranscribeProvider:
    """Azure Speech Fast Transcription client for MAI-Transcribe-2.5 ($0.10/hr)."""

    name = "azure"
    cost_usd_per_hour = 0.10

    def __init__(
        self,
        model: str = "MAI-Transcribe-2.5",
        endpoint: str | None = None,
        api_key: str | None = None,
        api_version: str = "2025-10-15",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.endpoint = (endpoint or os.environ.get("AZURE_SPEECH_ENDPOINT") or "").rstrip("/")
        self.api_key = api_key or os.environ.get("AZURE_SPEECH_KEY")
        self.api_version = api_version
        self.timeout = timeout

    def transcribe(
        self,
        audio_path: str | Path,
        options: TranscribeOptions | None = None,
    ) -> TranscriptOutput:
        if not self.endpoint or not self.api_key:
            raise RuntimeError("Set AZURE_SPEECH_ENDPOINT and AZURE_SPEECH_KEY to use Azure Speech.")
        opts = options or TranscribeOptions()
        path = Path(audio_path)
        definition = build_azure_fast_definition(self.model, opts)

        t0 = time.perf_counter()
        with path.open("rb") as f:
            resp = httpx.post(
                f"{self.endpoint}/speechtotext/transcriptions:transcribe",
                params={"api-version": self.api_version},
                headers={"Ocp-Apim-Subscription-Key": self.api_key},
                data={"definition": json.dumps(definition)},
                files={"audio": (path.name, f, "audio/wav")},
                timeout=self.timeout,
            )
        elapsed = time.perf_counter() - t0
        resp.raise_for_status()
        payload = resp.json()
        combined = payload.get("combinedPhrases") or []
        text = " ".join((c.get("text") or "").strip() for c in combined).strip()
        return TranscriptOutput(
            text=text,
            elapsed_seconds=elapsed,
            segments=list(payload.get("phrases") or []),
            raw=payload,
        )


class OnnxAsrProvider:
    """Local $0/hr ONNX Runtime ASR provider via onnx-asr (e.g. nemo-parakeet-tdt-0.6b-v3)."""

    name = "onnx-asr"
    cost_usd_per_hour = 0.0

    def __init__(
        self,
        model: str = "nemo-parakeet-tdt-0.6b-v3",
        providers: Sequence[str] | None = None,
    ) -> None:
        import onnx_asr
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except (OSError, RuntimeError):
                pass
        if providers is None:
            avail = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]

        self.model = model
        self._asr = onnx_asr.load_model(model, providers=list(providers))

    def transcribe(
        self,
        audio_path: str | Path,
        options: TranscribeOptions | None = None,
    ) -> TranscriptOutput:
        t0 = time.perf_counter()
        out = self._asr.recognize(str(audio_path))
        elapsed = time.perf_counter() - t0
        text = out if isinstance(out, str) else str(out)
        return TranscriptOutput(text=text.strip(), elapsed_seconds=elapsed)


class FasterWhisperProvider:
    """Local $0/hr CTranslate2 Whisper provider via faster-whisper."""

    name = "faster-whisper"
    cost_usd_per_hour = 0.0

    def __init__(
        self,
        model: str = "large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "float16",
        beam_size: int = 1,
    ) -> None:
        from faster_whisper import WhisperModel

        self.model = model
        self.beam_size = beam_size
        self._whisper = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(
        self,
        audio_path: str | Path,
        options: TranscribeOptions | None = None,
    ) -> TranscriptOutput:
        import numpy as np
        import soundfile as sf

        opts = options or TranscribeOptions()
        initial_prompt = ", ".join(opts.keywords[:200]) if opts.keywords else None
        audio, sr = sf.read(str(audio_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            new_len = round(len(audio) * 16000 / sr)
            audio = np.interp(
                np.linspace(0, len(audio) - 1, new_len, dtype=np.float32),
                np.arange(len(audio), dtype=np.float32),
                audio,
            ).astype(np.float32)

        t0 = time.perf_counter()
        segs, _ = self._whisper.transcribe(
            audio,
            language=opts.language,
            beam_size=self.beam_size,
            initial_prompt=initial_prompt,
            vad_filter=False,
        )
        seg_list = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs]
        elapsed = time.perf_counter() - t0
        text = " ".join(s["text"] for s in seg_list).strip()
        return TranscriptOutput(text=text, elapsed_seconds=elapsed, segments=seg_list)
