import os
import io
import time
from typing import Optional

import torch
import torchaudio
from fastapi import FastAPI, UploadFile, File, Query
from pydantic import BaseModel

import config as C
from model import CTCResNetRNN
from preprocessing import FeatureExtractor, TextTokenizer
from decoder import ctc_greedy_decode, ctc_beam_search

app = FastAPI(title="ASR-CTC API")

MODEL: Optional[CTCResNetRNN] = None
TOKENIZER: Optional[TextTokenizer] = None
EXTRACTOR: Optional[FeatureExtractor] = None
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(ckpt_path: str) -> CTCResNetRNN:
    state = torch.load(ckpt_path, map_location=DEVICE)
    cfg = state['config']
    model = CTCResNetRNN(
        in_channels=cfg['in_channels'],
        vocab_size=cfg['vocab_size'],
        rnn_type=cfg.get('rnn_type', C.RNN_TYPE),
    )
    model.load_state_dict(state['model_state'])
    model.to(DEVICE)
    model.eval()
    model.feature = cfg.get('feature', 'log_mel')
    return model


@app.on_event("startup")
async def startup_event():
    global MODEL, TOKENIZER, EXTRACTOR
    ckpt = os.environ.get('ASR_CHECKPOINT', 'checkpoints/best.pt')
    if not os.path.exists(ckpt):
        raise RuntimeError(f"Checkpoint not found at {ckpt}. Set ASR_CHECKPOINT env var.")
    MODEL = load_model(ckpt)
    TOKENIZER = TextTokenizer()
    EXTRACTOR = FeatureExtractor(getattr(MODEL, 'feature', 'log_mel'))


class Transcription(BaseModel):
    text: str
    inference_ms: float


@app.post("/transcribe", response_model=Transcription)
async def transcribe(file: UploadFile = File(...), decoder: str = Query('greedy', enum=['greedy', 'beam']), beam_size: int = Query(C.BEAM_SIZE)):
    assert MODEL is not None
    wav_bytes = await file.read()
    with torch.no_grad():
        wav_buf = io.BytesIO(wav_bytes)
        wav, sr = torchaudio.load(wav_buf)
        if wav.dim() == 2:
            wav = wav.mean(0, keepdim=True)
        if sr != C.SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, C.SAMPLE_RATE)
        feat = EXTRACTOR(wav)  # (C,F,T)
        x = feat.unsqueeze(0).to(DEVICE)
        lengths = torch.tensor([feat.shape[-1]], dtype=torch.long, device=DEVICE)
        t0 = time.time()
        with torch.inference_mode(), torch.cuda.amp.autocast(enabled=C.MIXED_PRECISION):
            logp, out_lens = MODEL.log_probs(x, lengths)
        lp = logp[:, 0, :out_lens[0]].cpu()
        if decoder == 'beam':
            ids = ctc_beam_search(lp, beam_size=beam_size, blank=C.BLANK_ID)
        else:
            ids = ctc_greedy_decode(lp, blank=C.BLANK_ID)
        text = TOKENIZER.ids_to_text(ids)
        dt_ms = (time.time() - t0) * 1000
    return Transcription(text=text, inference_ms=dt_ms)