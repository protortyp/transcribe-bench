import json

import pytest

from transcribe_bench.metrics import UtteranceResult, compute_summary, normalize_text
from transcribe_bench.providers import (
    MAX_MAI_KEYWORDS,
    TranscribeOptions,
    build_azure_fast_definition,
    build_openrouter_form_fields,
)


def test_openrouter_mai_transcribe_2_5_payload_with_keywords_and_diarization():
    opts = TranscribeOptions(
        language="en",
        diarize=True,
        keywords=("Parakeet", "Sortformer", "  ", "MAI-Transcribe-2.5"),
        transcribe_style="clean",
    )
    fields = build_openrouter_form_fields("microsoft/mai-transcribe-2.5", opts)
    assert fields["model"] == "microsoft/mai-transcribe-2.5"
    assert fields["response_format"] == "verbose_json"
    assert fields["language"] == "en"
    provider = json.loads(fields["provider"])
    azure = provider["options"]["azure"]
    assert azure["diarization"] == {"enabled": True}
    assert azure["phraseList"] == {"phrases": ["Parakeet", "Sortformer", "MAI-Transcribe-2.5"]}
    assert azure["enhancedMode"] == {"modelOptions": {"transcribeStyle": "clean"}}


def test_azure_fast_transcription_definition_caps_keywords_at_10k():
    many_keywords = tuple(f"term_{i}" for i in range(MAX_MAI_KEYWORDS + 50))
    opts = TranscribeOptions(language="de-DE", diarize=True, keywords=many_keywords)
    defn = build_azure_fast_definition("MAI-Transcribe-2.5", opts)
    assert defn["enhancedMode"] == {"enabled": True, "model": "MAI-Transcribe-2.5"}
    assert defn["locales"] == ["de-DE"]
    assert defn["diarization"] == {"enabled": True}
    assert len(defn["phraseList"]["phrases"]) == MAX_MAI_KEYWORDS


def test_normalize_and_compute_summary():
    assert normalize_text("Hello, World!  100%.") == "hello world 100"
    results = [
        UtteranceResult("a.wav", "The quick brown fox.", "the quick brown fox", 10.0, 0.05),
        UtteranceResult("b.wav", "Jumps over the lazy dog", "jumps over a lazy dog", 20.0, 0.10),
    ]
    summary = compute_summary("local", "parakeet", results, cost_usd_per_hour=0.0)
    assert summary.utterances == 2
    assert summary.total_audio_seconds == 30.0
    assert summary.wer == pytest.approx(1 / 9, abs=1e-4)
    assert summary.rtf == pytest.approx(0.005, abs=1e-5)
    assert summary.seconds_per_audio_hour == pytest.approx(18.0, abs=0.05)
