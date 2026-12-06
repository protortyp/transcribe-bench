# transcribe-bench

**Reproducible CLI & benchmark suite for Microsoft `MAI-Transcribe-2.5` (OpenRouter & Azure Foundry) vs. local `$0/hr` open-weight ASR (`Parakeet-TDT-0.6B-v3`, `Whisper-Large-v3-Turbo`).**

Microsoft AI released **MAI-Transcribe-2.5** in December 2026 (`<6s` per hour of audio, `4.5%` 64-language FLEURS WER, `$0.10/hr`, speaker diarization, and up to `10,000` custom bias keywords). `transcribe-bench` gives you:

1. **Ready-to-use `MAI-Transcribe-2.5` CLI & Python adapters** for both **OpenRouter** (`microsoft/mai-transcribe-2.5`) and **Azure Speech Fast Transcription** (`enhancedMode.model = "MAI-Transcribe-2.5"`), including `phraseList` (up to 10,000 custom bias keywords), `diarization`, and `transcribeStyle`.
2. **Drop-in local `$0/hr` open-weight runners** (`onnx-asr` for `nvidia/parakeet-tdt-0.6b-v3` and `faster-whisper` for `openai/whisper-large-v3-turbo` / `small`, with `soundfile` decoding so it does not break on `PyAV >= 19`).
3. **Apples-to-apples reproducible benchmarking** measuring normalized **WER**, **CER**, **Real-Time Factor (RTF)**, and **seconds per hour of audio**.

---

## Local RTX 3090 Benchmark (5-Language FLEURS Test, 250 Utterances / 51.14 min)

Measured on a single consumer **NVIDIA RTX 3090 (24 GB)** at **batch size 1** across 50 test utterances each from `google/fleurs` (`en_us`, `de_de`, `fr_fr`, `es_419`, `it_it`; 250 utterances, 51.14 minutes of speech; 3 warmup utterances excluded from timing; full raw metrics in [`benchmarks/rtx3090_fleurs5.json`](benchmarks/rtx3090_fleurs5.json)):

| Model / Engine | Runtime | License | 5-Lang WER | CER | Speed (sec / hr audio) | RTF | API Cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nvidia/parakeet-tdt-0.6b-v3`** | `onnx-asr` (ONNX CUDA, bsz=1) | `CC-BY-4.0` | **3.78%** | **1.39%** | **24.40 s/hr** (`147x` RT) | `0.00678` | **$0.00 / hr** |
| **`openai/whisper-large-v3-turbo`** | `faster-whisper` (FP16 CUDA, bsz=1) | `MIT` | **3.94%** | **1.42%** | **37.75 s/hr** (`95x` RT) | `0.01049` | **$0.00 / hr** |
| **`openai/whisper-small`** | `faster-whisper` (FP16 CUDA, bsz=1) | `MIT` | 8.65% | 2.98% | 33.55 s/hr (`107x` RT) | `0.00932` | **$0.00 / hr** |
| *Microsoft `MAI-Transcribe-2.5` (published ref.)*\* | *Cloud API (Foundry / OpenRouter)* | *Proprietary* | *4.5% (64 langs)*\* | *—* | *<6.0 s/hr*\* | *<0.0017*\* | *$0.10 / hr* |

### Per-Language WER Breakdown (RTX 3090, 50 utterances / language)

| Model | `en_us` | `de_de` | `fr_fr` | `es_419` | `it_it` | **5-Lang Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`parakeet-tdt-0.6b-v3` (ONNX)** | 5.30% | 4.75% | **4.23%** | 3.10% | **1.88%** | **3.78%** |
| **`whisper-large-v3-turbo` (FP16)** | **4.83%** | **3.50%** | 6.31% | **2.46%** | 2.64% | **3.94%** |
| **`whisper-small` (FP16)** | 6.13% | 8.83% | 14.91% | 5.24% | 7.38% | 8.65% |

*\*Microsoft's published reference metrics (`4.5%` WER across 64 FLEURS languages, `<6s/hr`) are shown strictly as published reference figures — not directly run on this 5-language subset. To benchmark `MAI-Transcribe-2.5` on the exact same 250 clips with your own OpenRouter or Azure key, run the single command below.*

---

## Installation

```bash
# Run CLI directly with uvx (no install needed):
uvx --from git+https://github.com/protortyp/transcribe-bench.git transcribe-bench --help

# Install CLI globally with uv (OpenRouter + Azure MAI-Transcribe-2.5 + metrics):
uv tool install git+https://github.com/protortyp/transcribe-bench.git

# Or install with local open-weight runners (onnx-asr + faster-whisper):
uv tool install "transcribe-bench[local] @ git+https://github.com/protortyp/transcribe-bench.git"

# Add to an existing Python project:
uv add git+https://github.com/protortyp/transcribe-bench.git
```

---

## Quickstart

### 1. Transcribe with `MAI-Transcribe-2.5` (10K Bias Keywords + Diarization)

**Via OpenRouter (`microsoft/mai-transcribe-2.5`):**

```bash
export OPENROUTER_API_KEY="sk-or-..."

transcribe-bench transcribe \
  --provider openrouter \
  --model microsoft/mai-transcribe-2.5 \
  --audio meeting.wav \
  --diarize \
  --keywords-file jargon.txt \
  --style clean \
  --json
```

**Via Azure Speech Fast Transcription (`MAI-Transcribe-2.5`):**

```bash
export AZURE_SPEECH_ENDPOINT="https://<region>.api.cognitive.microsoft.com"
export AZURE_SPEECH_KEY="..."

transcribe-bench transcribe \
  --provider azure \
  --model MAI-Transcribe-2.5 \
  --audio meeting.wav \
  --diarize \
  --keywords-file jargon.txt \
  --json
```

### 2. Reproduce the 5-Language FLEURS Benchmark (Cloud vs. Local)

```bash
# Download the exact 250-utterance 5-language FLEURS test manifest:
uv run --with pyarrow --with soundfile --with huggingface-hub scripts/prepare_fleurs5.py --out-dir data/fleurs5 --per-lang 50

# Evaluate local $0/hr Parakeet-TDT-0.6B-v3 (ONNX):
uv run --extra local transcribe-bench eval --provider onnx-asr --manifest data/fleurs5/manifest.jsonl

# Evaluate local $0/hr Whisper-Large-v3-Turbo (CTranslate2):
uv run --extra local transcribe-bench eval --provider faster-whisper --model large-v3-turbo --manifest data/fleurs5/manifest.jsonl

# Evaluate MAI-Transcribe-2.5 on the exact same 250 clips:
uv run transcribe-bench eval --provider openrouter --model microsoft/mai-transcribe-2.5 --manifest data/fleurs5/manifest.jsonl
```

---

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check src tests
```

## License

Apache-2.0
