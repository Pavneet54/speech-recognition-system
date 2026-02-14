from typing import List

# Audio and feature config
SAMPLE_RATE: int = 16000
N_MELS: int = 80
N_MFCC: int = 40
WIN_LENGTH_MS: int = 25
HOP_LENGTH_MS: int = 10
N_FFT: int = 400  # ~25ms at 16kHz
HOP_LENGTH: int = int(SAMPLE_RATE * (HOP_LENGTH_MS / 1000))
WIN_LENGTH: int = int(SAMPLE_RATE * (WIN_LENGTH_MS / 1000))

# Tokenizer config (CTC with blank index 0)
VOCAB_CHARS: str = " 'abcdefghijklmnopqrstuvwxyz"
BLANK_ID: int = 0

# Model config
CNN_CHANNELS: List[int] = [32, 64, 128]
CNN_STRIDES_TIME: List[int] = [2, 2, 2]  # total reduction factor 8 in time dim
RNN_HIDDEN: int = 512
RNN_LAYERS: int = 3
RNN_TYPE: str = "lstm"  # or "gru"
DROPOUT: float = 0.2

# Training config
LEARNING_RATE: float = 3e-4
BATCH_SIZE: int = 8
EPOCHS: int = 30
WEIGHT_DECAY: float = 1e-2
GRAD_CLIP: float = 5.0
MIXED_PRECISION: bool = True

# Decoding
BEAM_SIZE: int = 10