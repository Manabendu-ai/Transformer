import argparse
import random
import re
from pathlib import Path

import torch
import torch.nn as nn

from model import (
    build_padding_mask,
    build_subsequent_mask,
    build_transformer,
)

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"([.!?,'])", r" \1 ", text)
    return text.split()


class Vocabulary:
    def __init__(self):
        self.itos = ["<pad>", "<s>", "</s>", "<unk>"]
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def add(self, text: str):
        for token in tokenize(text):
            if token not in self.stoi:
                self.stoi[token] = len(self.itos)
                self.itos.append(token)

    def encode(self, text: str, max_len: int, add_special_tokens: bool = True):
        tokens = [self.stoi.get(token, UNK_IDX) for token in tokenize(text)]
        if add_special_tokens:
            tokens = [SOS_IDX] + tokens + [EOS_IDX]
        tokens = tokens[:max_len]
        return tokens + [PAD_IDX] * (max_len - len(tokens))

    def decode(self, indices: list[int]) -> str:
        tokens = []
        for index in indices:
            if index in (PAD_IDX, SOS_IDX):
                continue
            if index == EOS_IDX:
                break
            if 0 <= index < len(self.itos):
                tokens.append(self.itos[index])
        return " ".join(tokens).replace(" ' ", "'").replace(" .", ".").replace(" ,", ",").replace(" !", "!").replace(" ?", "?")


def load_pairs(path: Path) -> list[tuple[str, str]]:
    pairs = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                raise ValueError(f"Line {line_number} in {path} must contain two tab-separated sentences")
            source, target = (part.strip() for part in parts)
            if source and target:
                pairs.append((source, target))
    if not pairs:
        raise ValueError(f"No sentence pairs found in {path}")
    return pairs


def make_batch(pairs, source_vocab, target_vocab, max_len, device):
    source_ids = torch.tensor(
        [source_vocab.encode(source, max_len) for source, _ in pairs],
        dtype=torch.long,
        device=device,
    )
    target_ids = torch.tensor(
        [target_vocab.encode(target, max_len) for _, target in pairs],
        dtype=torch.long,
        device=device,
    )
    decoder_input = target_ids[:, :-1]
    labels = target_ids[:, 1:].contiguous()
    return source_ids, decoder_input, labels


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(args.data)
    pairs = load_pairs(data_path)

    source_vocab = Vocabulary()
    target_vocab = Vocabulary()
    for source, target in pairs:
        source_vocab.add(source)
        target_vocab.add(target)

    model = build_transformer(
        src_vocab_size=len(source_vocab),
        tar_vocab_size=len(target_vocab),
        src_seq_len=args.max_len,
        tar_seq_len=args.max_len,
        d_model=args.d_model,
        N=args.layers,
        h=args.heads,
        dropout=args.dropout,
        dff=args.dff,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.NLLLoss(ignore_index=PAD_IDX)

    for epoch in range(1, args.epochs + 1):
        random.shuffle(pairs)
        model.train()
        total_loss = 0.0
        for start in range(0, len(pairs), args.batch_size):
            batch = pairs[start:start + args.batch_size]
            source_ids, decoder_input, labels = make_batch(
                batch, source_vocab, target_vocab, args.max_len, device
            )
            source_mask = build_padding_mask(source_ids, PAD_IDX)
            target_mask = build_subsequent_mask(decoder_input.shape[1], device).to(device)

            optimizer.zero_grad()
            encoder_output = model.encode(source_ids, source_mask)
            decoder_output = model.decode(encoder_output, source_mask, decoder_input, target_mask)
            log_probs = model.project(decoder_output)
            loss = criterion(log_probs.view(-1, len(target_vocab)), labels.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            total_loss += loss.item() * len(batch)

        average_loss = total_loss / len(pairs)
        print(f"epoch {epoch}/{args.epochs} - loss: {average_loss:.4f}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "source_vocab": {"itos": source_vocab.itos, "stoi": source_vocab.stoi},
            "target_vocab": {"itos": target_vocab.itos, "stoi": target_vocab.stoi},
            "config": {
                "max_len": args.max_len,
                "d_model": args.d_model,
                "layers": args.layers,
                "heads": args.heads,
                "dropout": args.dropout,
                "dff": args.dff,
            },
        },
        output_path,
    )
    print(f"Saved checkpoint: {output_path}")


def load_checkpoint(path: Path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    source_data = checkpoint["source_vocab"]
    target_data = checkpoint["target_vocab"]

    source_vocab = Vocabulary()
    source_vocab.itos = source_data["itos"]
    source_vocab.stoi = source_data["stoi"]

    target_vocab = Vocabulary()
    target_vocab.itos = target_data["itos"]
    target_vocab.stoi = target_data["stoi"]

    config = checkpoint["config"]
    model = build_transformer(
        src_vocab_size=len(source_vocab),
        tar_vocab_size=len(target_vocab),
        src_seq_len=config["max_len"],
        tar_seq_len=config["max_len"],
        d_model=config["d_model"],
        N=config["layers"],
        h=config["heads"],
        dropout=0.0,
        dff=config["dff"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, source_vocab, target_vocab, config


def translate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, source_vocab, target_vocab, config = load_checkpoint(Path(args.checkpoint), device)

    source_ids = torch.tensor(
        [source_vocab.encode(args.text, config["max_len"])],
        dtype=torch.long,
        device=device,
    )
    source_mask = build_padding_mask(source_ids, PAD_IDX)

    with torch.no_grad():
        encoder_output = model.encode(source_ids, source_mask)
        decoder_ids = torch.tensor([[SOS_IDX]], dtype=torch.long, device=device)

        for _ in range(config["max_len"] - 1):
            target_mask = build_subsequent_mask(decoder_ids.shape[1], device)
            decoder_output = model.decode(
                encoder_output,
                source_mask,
                decoder_ids,
                target_mask,
            )
            log_probs = model.project(decoder_output[:, -1, :])
            next_token = log_probs.argmax(dim=-1)
            decoder_ids = torch.cat((decoder_ids, next_token.unsqueeze(1)), dim=1)
            if next_token.item() == EOS_IDX:
                break

    print(target_vocab.decode(decoder_ids[0].tolist()))


def demo(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, source_vocab, target_vocab, config = load_checkpoint(Path(args.checkpoint), device)
    pairs = load_pairs(Path(args.data))
    for source, _ in pairs[:args.count]:
        source_ids = torch.tensor([source_vocab.encode(source, config["max_len"])], dtype=torch.long, device=device)
        source_mask = build_padding_mask(source_ids, PAD_IDX)
        with torch.no_grad():
            encoder_output = model.encode(source_ids, source_mask)
            decoder_ids = torch.tensor([[SOS_IDX]], dtype=torch.long, device=device)
            for _ in range(config["max_len"] - 1):
                target_mask = build_subsequent_mask(decoder_ids.shape[1], device)
                decoder_output = model.decode(encoder_output, source_mask, decoder_ids, target_mask)
                next_token = model.project(decoder_output[:, -1, :]).argmax(dim=-1)
                decoder_ids = torch.cat((decoder_ids, next_token.unsqueeze(1)), dim=1)
                if next_token.item() == EOS_IDX:
                    break
        print(f"EN: {source}")
        print(f"IT: {target_vocab.decode(decoder_ids[0].tolist())}")


def build_parser():
    parser = argparse.ArgumentParser(description="English-to-Italian Transformer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train on a tab-separated parallel TSV")
    train_parser.add_argument("--data", default="data/en_it.tsv")
    train_parser.add_argument("--output", default="checkpoints/en_it.pt")
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--batch-size", type=int, default=8)
    train_parser.add_argument("--max-len", type=int, default=40)
    train_parser.add_argument("--d-model", type=int, default=128)
    train_parser.add_argument("--layers", type=int, default=3)
    train_parser.add_argument("--heads", type=int, default=4)
    train_parser.add_argument("--dff", type=int, default=256)
    train_parser.add_argument("--dropout", type=float, default=0.1)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--clip", type=float, default=1.0)
    train_parser.set_defaults(func=train)

    translate_parser = subparsers.add_parser("translate", help="Translate an English sentence")
    translate_parser.add_argument("text")
    translate_parser.add_argument("--checkpoint", default="checkpoints/en_it.pt")
    translate_parser.set_defaults(func=translate)

    demo_parser = subparsers.add_parser("demo", help="Translate the first rows of a dataset")
    demo_parser.add_argument("--checkpoint", default="checkpoints/en_it.pt")
    demo_parser.add_argument("--data", default="data/en_it.tsv")
    demo_parser.add_argument("--count", type=int, default=5)
    demo_parser.set_defaults(func=demo)

    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    arguments.func(arguments)
