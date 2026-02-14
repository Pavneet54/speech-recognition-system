import os
import argparse
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchaudio
from tqdm import tqdm

import config as C
from preprocessing import SpeechCollate, TextTokenizer
from model import CTCResNetRNN
from decoder import ctc_greedy_decode
from metrics import wer, cer


def make_dataloaders(data_root: str, feature: str, batch_size: int, num_workers: int = 4):
    train_set = torchaudio.datasets.LIBRISPEECH(root=data_root, url='train-clean-100', download=True)
    dev_set = torchaudio.datasets.LIBRISPEECH(root=data_root, url='dev-clean', download=True)

    # Dataset returns: (waveform, sample_rate, transcript, speaker_id, chapter_id, utterance_id)
    def collate_wrapper(batch):
        sel = [(w, sr, t) for (w, sr, t, *_rest) in batch]
        return SpeechCollate(feature)(sel)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              collate_fn=collate_wrapper, pin_memory=True)
    dev_loader = DataLoader(dev_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            collate_fn=collate_wrapper, pin_memory=True)
    return train_loader, dev_loader


def train_one_epoch(model, loader, optimizer, scaler, ctc_loss, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="Train", leave=False):
        x = batch.inputs.to(device)
        x_lens = batch.input_lengths.to(device)
        y = batch.targets.to(device)
        y_lens = batch.target_lengths.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=C.MIXED_PRECISION):
            logp, out_lens = model.log_probs(x, x_lens)
            loss = ctc_loss(logp, y, out_lens, y_lens)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


def evaluate(model, loader, tokenizer: TextTokenizer, device):
    model.eval()
    total_wer, total_cer, n_utts = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval", leave=False):
            x = batch.inputs.to(device)
            x_lens = batch.input_lengths.to(device)
            y = batch.targets
            y_lens = batch.target_lengths
            logp, out_lens = model.log_probs(x, x_lens)
            T, B, V = logp.shape
            for b in range(B):
                lp = logp[:, b, :out_lens[b]].cpu()  # (T', V)
                pred_ids = ctc_greedy_decode(lp, blank=C.BLANK_ID)
                hyp = tokenizer.ids_to_text(pred_ids)
                ref = tokenizer.ids_to_text(y[b, : y_lens[b]].tolist())
                total_wer += wer(ref, hyp)
                total_cer += cer(ref, hyp)
                n_utts += 1
    return (total_wer / max(1, n_utts), total_cer / max(1, n_utts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='librispeech', choices=['librispeech'])
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--epochs', type=int, default=C.EPOCHS)
    ap.add_argument('--batch_size', type=int, default=C.BATCH_SIZE)
    ap.add_argument('--feature', default='log_mel', choices=['log_mel', 'mfcc', 'stacked'])
    ap.add_argument('--rnn_type', default=C.RNN_TYPE, choices=['lstm', 'gru'])
    ap.add_argument('--lr', type=float, default=C.LEARNING_RATE)
    ap.add_argument('--save_dir', default='checkpoints')
    args = ap.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, dev_loader = make_dataloaders(args.data_root, args.feature, args.batch_size)

    in_channels = 2 if args.feature == 'stacked' else 1
    tokenizer = TextTokenizer()
    vocab_size = len(tokenizer.id2ch)

    model = CTCResNetRNN(
        in_channels=in_channels,
        vocab_size=vocab_size,
        rnn_type=args.rnn_type,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=C.WEIGHT_DECAY)
    scaler = torch.cuda.amp.GradScaler(enabled=C.MIXED_PRECISION)
    ctc_loss = nn.CTCLoss(blank=C.BLANK_ID, reduction='mean', zero_infinity=True)

    best_wer = 1e9
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, ctc_loss, device)
        dev_wer, dev_cer = evaluate(model, dev_loader, tokenizer, device)
        print(f"Epoch {epoch} | TrainLoss {train_loss:.4f} | Dev WER {dev_wer:.4f} CER {dev_cer:.4f}")

        ckpt_path = os.path.join(args.save_dir, f"epoch_{epoch}.pt")
        torch.save({
            'model_state': model.state_dict(),
            'config': {
                'in_channels': in_channels,
                'vocab_size': vocab_size,
                'rnn_type': args.rnn_type,
                'feature': args.feature,
            },
        }, ckpt_path)
        if dev_wer < best_wer:
            best_wer = dev_wer
            best_path = os.path.join(args.save_dir, 'best.pt')
            torch.save({
                'model_state': model.state_dict(),
                'config': {
                    'in_channels': in_channels,
                    'vocab_size': vocab_size,
                    'rnn_type': args.rnn_type,
                    'feature': args.feature,
                },
            }, best_path)
            print(f"Saved best checkpoint to {best_path}")


if __name__ == '__main__':
    main()