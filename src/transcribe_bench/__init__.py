"""Cloud (MAI-Transcribe-2.5) vs. local open-weight ASR benchmark & CLI."""

from .metrics import BenchmarkSummary, UtteranceResult, compute_summary, normalize_text
from .providers import (
    AzureMAITranscribeProvider,
    FasterWhisperProvider,
    OnnxAsrProvider,
    OpenRouterMAITranscribeProvider,
    TranscribeOptions,
    TranscriptOutput,
)

__all__ = [
    "AzureMAITranscribeProvider",
    "BenchmarkSummary",
    "FasterWhisperProvider",
    "OnnxAsrProvider",
    "OpenRouterMAITranscribeProvider",
    "TranscribeOptions",
    "TranscriptOutput",
    "UtteranceResult",
    "compute_summary",
    "normalize_text",
]
__version__ = "0.1.0"
