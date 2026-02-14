# End-to-End Speech-to-Text (CTC) System

This project implements a modular, from-scratch Speech-to-Text (ASR) system using deep learning with:

- MFCC and log-mel spectrogram feature extraction
- ResNet-based CNN feature extractor + BiLSTM/GRU sequence model
- CTC loss for alignment-free training
- Greedy and beam search decoding
- Training and evaluation on LibriSpeech (and optional Common Voice via 🤗 Datasets)
- WER and CER computation
- Inference CLI and FastAPI REST API for real-time transcription

## Project Structure

- `config.py` – Centralized configuration and hyperparameters
- `preprocessing.py` – Feature extraction (MFCC, log-mel), tokenizer, collate
- `model.py` – ResNet CNN + RNN (LSTM/GRU) with CTC head
- `decoder.py` – Greedy and CTC beam search decoders
- `metrics.py` – WER and CER metrics (Levenshtein)
- `train.py` – Training loop, LibriSpeech data pipeline, validation, checkpointing
- `inference.py` – CLI inference and latency-optimized path
- `api.py` – FastAPI REST API for real-time transcription

## Quickstart

1. Create environment and install deps

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Prepare LibriSpeech data (example)

```bash
# Download train-clean-100 and dev-clean with torchaudio lazily on first run
# Or pre-download and set LIBRISPEECH data path in --data_root
```

3. Train

```bash
python train.py --dataset librispeech --data_root /path/to/LibriSpeech \
  --epochs 30 --batch_size 8 --feature log_mel --rnn_type lstm
```

4. Inference (CLI)

```bash
python inference.py --checkpoint checkpoints/best.pt --audio sample.wav --decoder beam --beam_size 10
```

5. API

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
# POST /transcribe with audio file
```

## Architecture Overview

- CNN front-end: Small ResNet that reduces the time axis (stride in time), learns robust features from spectrograms.
- RNN back-end: Multi-layer bidirectional LSTM/GRU to model temporal dependencies.
- CTC head: Linear projection + log-softmax; CTC loss aligns variable-length inputs and outputs.
- Decoding: Greedy for speed, prefix beam search for accuracy (no LM by default).

## Detailed Architecture

- Input: 16 kHz mono waveform → `FeatureExtractor` produces `log-mel` or `mfcc` features with shape `(C,F,T)` where `C∈{1,2}`.
- CNN (ResNet blocks): strides across frequency and time; total time reduction factor equals product of time strides (default 8×). Output `(B,C',F',T')`.
- Flatten for RNN: reshape to `(T', B, C'·F')`.
- RNN: Multi-layer bidirectional `LSTM` or `GRU` with dropout. Output `(T', B, 2·H)`.
- CTC head: Linear → `log_softmax` over vocabulary (blank index `0`).
- Lengths: Output time lengths are `⌊input_len / time_reduction⌋`, used by CTC.

Key choices:
- Vocabulary: space + lowercase a–z and apostrophe; blank at index 0.
- Features: `log-mel` usually performs better; `mfcc` available; `stacked` concatenates both for richer inputs.
- Collation: Resampling, channel-averaging to mono, dynamic zero-padding by max time length in batch.

## Usage

### Train on LibriSpeech

```bash
python train.py --dataset librispeech \
  --data_root /path/to/LibriSpeech \
  --epochs 30 --batch_size 8 \
  --feature log_mel --rnn_type lstm
```

- Checkpoints: saved in `checkpoints/epoch_*.pt` and `checkpoints/best.pt`.
- Mixed precision: enabled by default; set in `config.py`.
- GPU: automatically used if available.

### Evaluate (dev-clean during training)

- The script prints dev WER/CER after each epoch.
- Decoding in eval uses greedy for speed; for beam evaluation, adapt `evaluate()` to call the beam decoder.

### Inference (CLI)

```bash
python inference.py --checkpoint checkpoints/best.pt --audio sample.wav \
  --decoder greedy            # or --decoder beam --beam_size 10 \
  --jit                       # optional TorchScript for speed
```

### REST API

1) Export checkpoint path:

```bash
export ASR_CHECKPOINT=checkpoints/best.pt
uvicorn api:app --host 0.0.0.0 --port 8000
```

2) Transcribe an audio file:

```bash
curl -X POST "http://localhost:8000/transcribe?decoder=greedy" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample.wav"
```

Response:

```json
{"text": "transcribed text", "inference_ms": 42.3}
```

## Benchmarking

- Training throughput:
  - Log samples/s from DataLoader (batch_size · steps / time).
  - Track GPU utilization with `nvidia-smi`, `torch.cuda.utilization()` if available.
- Validation quality:
  - Report WER/CER on `dev-clean` per epoch; keep `best.pt` by WER.
- Inference latency:
  - Measure with warmup (3–5 runs) and report p50/p90/p99 on 1–5 s clips.
  - Test `--decoder greedy` vs `--decoder beam` with different `--beam_size`.
  - Benchmark CPU vs GPU, and `--jit` vs eager.
- Ablations:
  - Features: `log_mel` vs `mfcc` vs `stacked`.
  - RNN layers and hidden size.
  - Time-stride choices in CNN and beam size.

## Performance Tips

- Data loading:
  - Use `num_workers>0`, `pin_memory=True`, and enable `persistent_workers=True` by extending the DataLoader config.
  - Bucket batches by length (optional future enhancement) to reduce padding.
- Training:
  - Keep AMP on; use `AdamW`, gradient clipping, and reasonable weight decay.
  - Enable `torch.backends.cudnn.benchmark = True` for stable input sizes.
- Inference:
  - Prefer greedy for real-time; use small beam (e.g., 5–10) for accuracy-sensitive workloads.
  - Use `--jit` to trace and accelerate the forward.
  - On CPU, try dynamic quantization for RNNs:

```python
import torch
from model import CTCResNetRNN
model = ...  # load
model.rnn = torch.quantization.quantize_dynamic(model.rnn, {torch.nn.LSTM, torch.nn.GRU}, dtype=torch.qint8)
```

  - Consider ONNX export for deployment environments optimized for ONNX Runtime.
- Beam search:
  - Prune with top-k per time step on `log_probs` to limit candidate expansions.
  - Reduce beam size for lower latency; cache prefix scores between frames.
- Streaming (advanced):
  - Chunk features into overlapping windows, carry RNN states, and stitch partial hypotheses.

## Limitations & Next Steps

- Current training pipeline covers LibriSpeech; adding Common Voice support is straightforward via 🤗 Datasets (`datasets.load_dataset('mozilla-foundation/common_voice_XX', split=...)`).
- Add bucketing sampler, scheduler warmup, and learning-rate decay.
- Optional language model integration in beam search for further WER gains.# speech-recognition-system
