from typing import List, Tuple, Dict
import torch
import torchaudio
from torchaudio import functional as F
from dataclasses import dataclass

import config as C

class TextTokenizer:
    def __init__(self, vocab: str = C.VOCAB_CHARS):
        self.blank_id = C.BLANK_ID
        symbols = ["<blank>"] + list(vocab)
        self.id2ch = symbols
        self.ch2id = {ch: i for i, ch in enumerate(symbols)}
        # Ensure space exists
        assert " " in vocab, "Space must be in VOCAB_CHARS"

    def normalize(self, text: str) -> str:
        text = text.lower()
        allowed = set(self.id2ch[1:])  # exclude blank
        text = ''.join(ch if ch in allowed else ' ' for ch in text)
        text = ' '.join(text.split())
        return text

    def text_to_ids(self, text: str) -> List[int]:
        text = self.normalize(text)
        return [self.ch2id[ch] for ch in text]

    def ids_to_text(self, ids: List[int]) -> str:
        return ''.join(self.id2ch[i] for i in ids if i != self.blank_id)


class FeatureExtractor:
    def __init__(self, feature_type: str = "log_mel"):
        assert feature_type in {"log_mel", "mfcc", "stacked"}
        self.feature_type = feature_type
        self.sample_rate = C.SAMPLE_RATE
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=C.SAMPLE_RATE,
            n_fft=C.N_FFT,
            hop_length=C.HOP_LENGTH,
            win_length=C.WIN_LENGTH,
            n_mels=C.N_MELS,
            power=2.0,
            normalized=False,
            center=True,
        )
        self.amp2db = torchaudio.transforms.AmplitudeToDB(stype="power")
        self.mfcc = torchaudio.transforms.MFCC(
            sample_rate=C.SAMPLE_RATE,
            n_mfcc=C.N_MFCC,
            melkwargs={
                "n_fft": C.N_FFT,
                "hop_length": C.HOP_LENGTH,
                "win_length": C.WIN_LENGTH,
                "n_mels": C.N_MELS,
                "center": True,
            },
        )

    def _log_mel(self, wav: torch.Tensor) -> torch.Tensor:
        mel = self.melspec(wav)
        mel_db = self.amp2db(mel)
        return mel_db  # (n_mels, T)

    def _mfcc(self, wav: torch.Tensor) -> torch.Tensor:
        return self.mfcc(wav)  # (n_mfcc, T)

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: (1, N)
        if self.feature_type == "log_mel":
            feat = self._log_mel(wav)
            return feat.unsqueeze(0)  # (1, F, T)
        elif self.feature_type == "mfcc":
            feat = self._mfcc(wav)
            return feat.unsqueeze(0)
        else:  # stacked
            mel = self._log_mel(wav)
            mf = self._mfcc(wav)
            # Pad freq dim to match if needed
            if mel.size(0) != mf.size(0):
                Fdim = max(mel.size(0), mf.size(0))
                mel_p = torch.zeros(Fdim, mel.size(1), dtype=mel.dtype)
                mf_p = torch.zeros(Fdim, mf.size(1), dtype=mf.dtype)
                mel_p[: mel.size(0)] = mel
                mf_p[: mf.size(0)] = mf
                mel, mf = mel_p, mf_p
            stacked = torch.stack([mel, mf], dim=0)  # (2, F, T)
            return stacked


@dataclass
class Batch:
    inputs: torch.Tensor         # (B, C, F, T)
    input_lengths: torch.Tensor  # (B,)
    targets: torch.Tensor        # (B, L)
    target_lengths: torch.Tensor # (B,)


class SpeechCollate:
    def __init__(self, feature_type: str = "log_mel"):
        self.extractor = FeatureExtractor(feature_type)
        self.tokenizer = TextTokenizer()
        self.target_sample_rate = C.SAMPLE_RATE

    def _resample(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if sr != self.target_sample_rate:
            wav = F.resample(wav, sr, self.target_sample_rate)
        return wav

    def __call__(self, batch: List[Tuple[torch.Tensor, int, str]]) -> Batch:
        feats, feat_lens, labels, lab_lens = [], [], [], []
        for wav, sr, txt in batch:
            if wav.dim() == 2:
                wav = wav.mean(0, keepdim=True)
            elif wav.dim() == 1:
                wav = wav.unsqueeze(0)
            wav = self._resample(wav, sr)
            feat = self.extractor(wav)  # (C?, F, T) with C in {1,2}
            feats.append(feat)
            feat_lens.append(feat.shape[-1])
            ids = torch.tensor(self.tokenizer.text_to_ids(txt), dtype=torch.long)
            labels.append(ids)
            lab_lens.append(len(ids))

        Cdim = feats[0].size(0)
        Fdim = max(f.size(1) for f in feats)
        Tmax = max(f.size(2) for f in feats)
        Lmax = max(l.size(0) for l in labels) if labels else 0

        x = torch.zeros(len(batch), Cdim, Fdim, Tmax)
        for i, f in enumerate(feats):
            x[i, :, : f.size(1), : f.size(2)] = f
        x_lens = torch.tensor(feat_lens, dtype=torch.long)

        y = torch.zeros(len(batch), Lmax, dtype=torch.long)
        for i, l in enumerate(labels):
            y[i, : l.size(0)] = l
        y_lens = torch.tensor(lab_lens, dtype=torch.long)

        return Batch(inputs=x, input_lengths=x_lens, targets=y, target_lengths=y_lens)