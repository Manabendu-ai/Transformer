# Transformer from Scratch

A PyTorch implementation of the encoder-decoder Transformer architecture described in *Attention Is All You Need*. The project implements embeddings, sinusoidal positional encoding, scaled dot-product attention, multi-head attention, residual connections, layer normalization, feed-forward blocks, and the final vocabulary projection.

## Features

- Multi-head scaled dot-product attention
- Encoder and decoder stacks
- Padding masks and autoregressive causal masks
- Sinusoidal positional encoding
- Residual pre-norm blocks
- Log-softmax output projection
- Xavier initialization

## Setup

```bash
cd transformer
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

For a smaller environment, PyTorch is the only runtime package required:

```bash
pip install torch
```

## Quick Start

```python
import torch

from model import (
    build_padding_mask,
    build_subsequent_mask,
    build_transformer,
)

PAD_IDX = 0
SRC_VOCAB_SIZE = 100
TGT_VOCAB_SIZE = 100
SRC_SEQ_LEN = 20
TGT_SEQ_LEN = 20

transformer = build_transformer(
    src_vocab_size=SRC_VOCAB_SIZE,
    tar_vocab_size=TGT_VOCAB_SIZE,
    src_seq_len=SRC_SEQ_LEN,
    tar_seq_len=TGT_SEQ_LEN,
    d_model=32,
    N=2,
    h=4,
    dropout=0.1,
    dff=64,
)

src = torch.randint(1, SRC_VOCAB_SIZE, (2, SRC_SEQ_LEN))
tgt = torch.randint(1, TGT_VOCAB_SIZE, (2, TGT_SEQ_LEN))

src_mask = build_padding_mask(src, PAD_IDX)
tgt_mask = build_subsequent_mask(TGT_SEQ_LEN, device=tgt.device)

encoder_output = transformer.encode(src, src_mask)
decoder_output = transformer.decode(
    encoder_output,
    src_mask,
    tgt,
    tgt_mask,
)
log_probs = transformer.project(decoder_output)

print(log_probs.shape)  # (batch_size, target_sequence_length, target_vocab_size)
```

## Tensor Shapes

- Source and target token IDs: `(batch_size, sequence_length)`
- Embeddings: `(batch_size, sequence_length, d_model)`
- Padding mask: `(batch_size, 1, 1, sequence_length)`
- Causal mask: `(1, 1, sequence_length, sequence_length)`
- Encoder/decoder output: `(batch_size, sequence_length, d_model)`
- Projection log probabilities: `(batch_size, sequence_length, target_vocab_size)`

## Validation

Run a complete tiny forward pass:

```bash
python - <<'PY'
import torch
from model import build_transformer

model = build_transformer(100, 100, 20, 20, d_model=32, N=2, h=4, dropout=0.1, dff=64)
src = torch.randint(0, 100, (2, 20))
tgt = torch.randint(0, 100, (2, 20))
src_mask = torch.ones(2, 1, 1, 20, dtype=torch.bool)
tgt_mask = torch.ones(2, 1, 20, 20, dtype=torch.bool).tril()

encoder_output = model.encode(src, src_mask)
decoder_output = model.decode(encoder_output, src_mask, tgt, tgt_mask)
output = model.project(decoder_output)
print(output.shape)
PY
```

Expected output:

```text
torch.Size([2, 20, 100])
```

## English-to-Italian Translation

The project includes a complete translation pipeline in `translate.py`:

- Loads tab-separated English/Italian sentence pairs
- Builds separate source and target word vocabularies
- Trains the Transformer with padding-aware negative log-likelihood loss
- Saves a checkpoint containing model weights and vocabularies
- Translates text with greedy autoregressive decoding

### Train

The bundled dataset is in `data/en_it.tsv`. Each line uses the format:

```text
English sentence<TAB>Italian sentence
```

Train with:

```bash
python translate.py train --epochs 100 --batch-size 8
```

The model uses CPU or CUDA automatically. The default checkpoint is `checkpoints/en_it.pt`.

To train on a larger parallel dataset:

```bash
python translate.py train --data /path/to/pairs.tsv --epochs 20
```

### Translate

```bash
python translate.py translate "How are you?" --checkpoint checkpoints/en_it.pt
```

Translate several bundled examples:

```bash
python translate.py demo --checkpoint checkpoints/en_it.pt --count 10
```

The bundled corpus is intentionally small. It demonstrates the complete workflow but is not enough for production-quality translation. For better results, use a large English-Italian TSV dataset and increase model size and training epochs.

## Training Note

During training, pass a shifted-right target sequence to `decode` and the original target labels to a cross-entropy or negative-log-likelihood loss over the projected log probabilities.

## Transformer Architecture
```mermaid
flowchart BT
    %% ENCODER
    subgraph ENC["Encoder (Nx)"]
        direction BT
        EMB_IN["Input<br/>Embedding"]
        MHA_E["Multi-Head<br/>Attention"]
        AN1_E["Add & Norm"]
        FF_E["Feed<br/>Forward"]
        AN2_E["Add & Norm"]

        EMB_IN --> MHA_E --> AN1_E --> FF_E --> AN2_E
        EMB_IN -.->|residual| AN1_E
        AN1_E -.->|residual| AN2_E
    end

    INPUTS["Inputs"] --> EMB_IN
    PE_IN(("Positional<br/>Encoding")) --> EMB_IN

    %% DECODER
    subgraph DEC["Decoder (Nx)"]
        direction BT
        EMB_OUT["Output<br/>Embedding"]
        MMHA["Masked<br/>Multi-Head<br/>Attention"]
        AN1_D["Add & Norm"]
        MHA_D["Multi-Head<br/>Attention"]
        AN2_D["Add & Norm"]
        FF_D["Feed<br/>Forward"]
        AN3_D["Add & Norm"]

        EMB_OUT --> MMHA --> AN1_D --> MHA_D --> AN2_D --> FF_D --> AN3_D
        EMB_OUT -.->|residual| AN1_D
        AN1_D -.->|residual| AN2_D
        AN2_D -.->|residual| AN3_D
    end

    OUTPUTS["Outputs<br/>(shifted right)"] --> EMB_OUT
    PE_OUT(("Positional<br/>Encoding")) --> EMB_OUT

    %% Cross-attention: encoder output feeds decoder's second attention block
    AN2_E ==>|"K, V"| MHA_D

    %% OUTPUT HEAD
    AN3_D --> LIN["Linear"] --> SM["Softmax"] --> PROB["Output<br/>Probabilities"]

    %% STYLES
    classDef embed fill:#fadadd,stroke:#333,color:#000
    classDef attn fill:#fde0b8,stroke:#333,color:#000
    classDef ff fill:#bfe3f5,stroke:#333,color:#000
    classDef norm fill:#f3f5b5,stroke:#333,color:#000
    classDef lin fill:#dcdcf5,stroke:#333,color:#000
    classDef soft fill:#cfe8cf,stroke:#333,color:#000
    classDef io fill:#fff,stroke:none,color:#000

    class EMB_IN,EMB_OUT embed
    class MHA_E,MMHA,MHA_D attn
    class FF_E,FF_D ff
    class AN1_E,AN2_E,AN1_D,AN2_D,AN3_D norm
    class LIN lin
    class SM soft
    class INPUTS,OUTPUTS,PROB io
```
