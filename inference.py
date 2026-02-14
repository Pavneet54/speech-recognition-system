import argparse
import os
import time
from typing import Optional

import torch
import torchaudio

import config as C
from preprocessing import FeatureExtractor, TextTokenizer
from model import CTCResNetRNN
from decoder import ctc_greedy_decode, ctc_beam_search


def load_model(ckpt_path: str, device: torch.device) -> CTCResNetRNN:
    state = torch.load(ckpt_path, map_location=device)
    cfg = state['config']
    model = CTCResNetRNN(
        in_channels=cfg['in_channels'],
        vocab_size=cfg['vocab_size'],
        rnn_type=cfg.get('rnn_type', C.RNN_TYPE),
    )
    model.load_state_dict(state['model_state'])
    model.to(device)
    model.eval()
    model.feature = cfg.get('feature', 'log_mel')
    return model


def transcribe(model: CTCResNetRNN, audio_path: str, decoder: str = 'greedy', beam_size: int = 10,
               jit: bool = False, device: Optional[torch.device] = None):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    wav, sr = torchaudio.load(audio_path)
    if wav.dim() == 2:
        wav = wav.mean(0, keepdim=True)
    if sr != C.SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, C.SAMPLE_RATE)

    extractor = FeatureExtractor(getattr(model, 'feature', 'log_mel'))
    feat = extractor(wav)  # (C,F,T)
    Bx = feat.unsqueeze(0)
    lens = torch.tensor([feat.shape[-1]], dtype=torch.long)

    model = model.to(device)
    Bx = Bx.to(device)
    lens = lens.to(device)

    if jit:
        # Trace a copy of model for inference speed
        with torch.no_grad():
            traced = torch.jit.trace(model, (Bx, lens))
            model = traced

    start = time.time()
    with torch.inference_mode(), torch.cuda.amp.autocast(enabled=C.MIXED_PRECISION):
        logp, out_lens = model.log_probs(Bx, lens)
    infer_ms = (time.time() - start) * 1000

    lp = logp[:, 0, :out_lens[0]].cpu()
    if decoder == 'beam':
        ids = ctc_beam_search(lp, beam_size=beam_size, blank=C.BLANK_ID)
    else:
        ids = ctc_greedy_decode(lp, blank=C.BLANK_ID)

    tokenizer = TextTokenizer()
    text = tokenizer.ids_to_text(ids)
    return text, infer_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--audio', required=True)
    ap.add_argument('--decoder', default='greedy', choices=['greedy', 'beam'])
    ap.add_argument('--beam_size', type=int, default=C.BEAM_SIZE)
    ap.add_argument('--jit', action='store_true')
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    args = ap.parse_args()

    device = torch.device('cuda' if (args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')
    model = load_model(args.checkpoint, device)
    text, infer_ms = transcribe(model, args.audio, decoder=args.decoder, beam_size=args.beam_size, jit=args.jit, device=device)
    print(text)
    print(f"Inference time: {infer_ms:.2f} ms")


if __name__ == '__main__':
    main()