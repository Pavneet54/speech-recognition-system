from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


def conv3x3(in_ch, out_ch, stride=(1, 1)):
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=(1, 1)):
        super().__init__()
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = conv3x3(out_ch, out_ch, (1, 1))
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != (1, 1) or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(identity)
        out += identity
        out = self.relu(out)
        return out


class CTCResNetRNN(nn.Module):
    def __init__(self, in_channels: int, vocab_size: int,
                 cnn_channels: List[int] = None,
                 cnn_strides_time: List[int] = None,
                 rnn_hidden: int = C.RNN_HIDDEN,
                 rnn_layers: int = C.RNN_LAYERS,
                 rnn_type: str = C.RNN_TYPE,
                 dropout: float = C.DROPOUT):
        super().__init__()
        self.vocab_size = vocab_size
        self.cnn_channels = cnn_channels or C.CNN_CHANNELS
        self.cnn_strides_time = cnn_strides_time or C.CNN_STRIDES_TIME

        layers = []
        in_ch = in_channels
        self.time_reduction = 1
        # Couple time and freq stride: (2, s_t)
        for i, (out_ch, s_t) in enumerate(zip(self.cnn_channels, self.cnn_strides_time)):
            stride = (2, s_t)
            layers.append(BasicBlock(in_ch, out_ch, stride=stride))
            layers.append(BasicBlock(out_ch, out_ch, stride=(1, 1)))
            in_ch = out_ch
            self.time_reduction *= s_t
        self.cnn = nn.Sequential(*layers)

        self.relu = nn.ReLU(inplace=True)

        # Will infer flattened feature dim at runtime
        self.rnn_hidden = rnn_hidden
        self.rnn_layers = rnn_layers
        self.rnn_type = rnn_type.lower()
        self.dropout = dropout

        self.rnn = None  # lazy creation on first forward
        self.fc = None

    def _build_rnn(self, feat_dim: int):
        if self.rnn_type == "lstm":
            rnn = nn.LSTM(feat_dim, self.rnn_hidden, num_layers=self.rnn_layers,
                          batch_first=False, bidirectional=True, dropout=self.dropout)
        else:
            rnn = nn.GRU(feat_dim, self.rnn_hidden, num_layers=self.rnn_layers,
                         batch_first=False, bidirectional=True, dropout=self.dropout)
        fc = nn.Linear(self.rnn_hidden * 2, self.vocab_size)
        self.rnn = rnn
        self.fc = fc
        self.add_module("rnn_impl", self.rnn)
        self.add_module("fc_impl", self.fc)

    def reduced_lengths(self, in_lengths: torch.Tensor) -> torch.Tensor:
        # Only time dimension reduced by product of time strides
        return torch.div(in_lengths, self.time_reduction, rounding_mode='floor')

    def forward(self, x: torch.Tensor, in_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, F, T)
        out = self.cnn(x)  # (B, C', F', T')
        B, Cc, Ff, Tt = out.shape
        out = out.permute(0, 3, 1, 2).contiguous()  # (B, T', C', F')
        out = out.view(B, Tt, Cc * Ff)  # (B, T', Feat)
        out = out.permute(1, 0, 2).contiguous()  # (T', B, Feat)

        if self.rnn is None:
            self._build_rnn(Cc * Ff)

        out, _ = self.rnn(out)  # (T', B, 2H)
        logits = self.fc(out)   # (T', B, V)
        out_lengths = self.reduced_lengths(in_lengths)
        return logits, out_lengths

    def log_probs(self, x: torch.Tensor, in_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, out_lengths = self.forward(x, in_lengths)
        return F.log_softmax(logits, dim=-1), out_lengths