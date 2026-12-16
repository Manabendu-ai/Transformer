import math

import torch
import torch.nn as nn


def build_padding_mask(tokens: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """Return a mask with shape (batch, 1, 1, seq_len)."""
    return (tokens != pad_idx).unsqueeze(1).unsqueeze(2)


def build_subsequent_mask(seq_len: int, device=None) -> torch.Tensor:
    """Return a lower-triangular causal mask with shape (1, 1, seq_len, seq_len)."""
    mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
    return torch.tril(mask).unsqueeze(0).unsqueeze(0)


class InputEmbeddings(nn.Module):

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embeddings = nn.Embedding(vocab_size, d_model)


    def forward(self, x):
        return self.embeddings(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):

    # seq_len : maximum len of the sentence
    # dropout : to make the model less overfit
    def __init__(self, d_model: int, seq_len: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        # create a matrix of dimension : (seq_len, d_model)
        pe = torch.zeros(seq_len, d_model)
        # create a vector of shape(seq_len , 1)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        # apply sin to even positions and cos to odd positions
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0) # (1, seq_len, d_model)
        self.register_buffer('pe', pe)


    def forward(self, x):
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False)
        return self.dropout(x)


class LayerNormalization(nn.Module):

    def __init__(self, eps: float = 10**-6) -> None:
        """
        In the LayerNormalization the mean and the variance of each batch is calculated independently of the other batches.
        Then the values in the batch are updated with the mean, variance, alpha and bias parameters.
        """
        super().__init__()
        self.eps = eps # numerical stability for division by zero
        self.alpha = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))


    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias


class FeedForwardBlock(nn.Module):

    def __init__(self, d_model: int, dff: int, dropout: float):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dff) # w1 and B1
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dff, d_model) # w2 and B2


    def forward(self, x):
        # (Batch, Seq_len, d_model) --> (Batch, seq_len, dff) --> (Batch, seq_len, d_model)
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))



class MultiHeadAttention(nn.Module):

    def __init__(self, d_model: int, h: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.h = h
        assert d_model % h == 0, "d_model is not divisible by h"
        self.dk = d_model // h
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)

        self.wo = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)


    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        dk = query.shape[-1]
        #(Batch, h, seq_len, dk) --> (Batch, h, seq_len, seq_len)
        attention_scores = (query @ key.transpose(-2,-1)) / math.sqrt(dk)

        # applying mask before softmax
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        attention_scores = attention_scores.softmax(dim = -1) # (Batch, h, seq_len, seq_len)
        if dropout is not None:
            attention_scores = dropout(attention_scores)

        return (attention_scores @ value), attention_scores


    def forward(self, q, k, v, mask):
        # Mask is used when we dont want certain words to interact with some words
        query = self.wq(q) # (Batch, Seq_len, d_model) -> (Batch, Seq_len, d_model)
        key = self.wk(k) # (Batch, Seq_len, d_model) -> (Batch, Seq_len, d_model)
        value = self.wv(v) # (Batch, Seq_len, d_model) -> (Batch, Seq_len, d_model)


        # (Batch, Seq_len, d_model) -> (Batch, Seq_len, h, dk) -> (Batch, h, Seq_len, dk)
        query = query.view(query.shape[0], query.shape[1], self.h, self.dk).transpose(1,2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.dk).transpose(1,2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.dk).transpose(1,2)


        x, self.attention_scores = MultiHeadAttention.attention(
            query, key, value, mask, self.dropout
        )

        # (Batch, h, seq_len, dk) --> (Batch, seq_len, h, dk) --> (Batch, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.dk)
        # (Batch, seq_len, d_model) --> (Batch, seq_len, d_model)
        return self.wo(x)



class ResidualConnection(nn.Module):

    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class EncoderBlock(nn.Module):

    def __init__(self, self_attention_block: MultiHeadAttention, feed_forward_block: FeedForwardBlock, dropout: float):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connection = nn.ModuleList(
            [ResidualConnection(dropout) for _ in range(2)]
        )


    def forward(self, x, src_mask):
        x = self.residual_connection[0](x, lambda x : self.self_attention_block(x, x, x, src_mask))
        x = self.residual_connection[1](x, self.feed_forward_block)
        return x


class Encoder(nn.Module):

    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class DecoderBlock(nn.Module):

    def __init__(self, self_attention_block: MultiHeadAttention, cross_attention_block: MultiHeadAttention, feed_forward_block: FeedForwardBlock, dropout:float):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connection = nn.ModuleList(
            [ResidualConnection(dropout) for _ in range(3)]
        )


    def forward(self, x, encoder_output, src_mask, tar_mask):
        x = self.residual_connection[0](x, lambda x : self.self_attention_block(x, x, x, tar_mask))
        x = self.residual_connection[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
        x = self.residual_connection[2](x, self.feed_forward_block)
        return x

class Decoder(nn.Module):

    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self, x, encoder_output, src_mask, tar_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tar_mask)
        return self.norm(x)


class ProjectionLayer(nn.Module):

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        #(Batch, seq_len, d_model) --> (Batch, seq_len, vocab_size)
        return torch.log_softmax(self.proj(x), dim=-1)


class Transformer(nn.Module):

    def __init__(self, 
            encoder: Encoder,
            decoder: Decoder,
            src_emd: InputEmbeddings,
            tar_emd: InputEmbeddings,
            src_pos: PositionalEncoding,
            tar_pos: PositionalEncoding,
            projection_layer: ProjectionLayer
        ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_emd = src_emd
        self.tar_emd = tar_emd
        self.src_pos = src_pos
        self.tar_pos = tar_pos
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        src = self.src_emd(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)

    def decode(self, encoder_output, src_mask, tar, tar_mask):
        tar = self.tar_emd(tar)
        tar = self.tar_pos(tar)
        return self.decoder(tar, encoder_output, src_mask, tar_mask)

    def project(self, x):
        return self.projection_layer(x)


def build_transformer(src_vocab_size: int, tar_vocab_size: int,
                      src_seq_len: int, tar_seq_len: int,
                      d_model:int = 512, N: int = 6, h: int= 8,
                      dropout: float = 0.1, dff: int = 2048
    )->Transformer:
    src_emd= InputEmbeddings(d_model, src_vocab_size)
    tar_emd= InputEmbeddings(d_model, tar_vocab_size)

    src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
    tar_pos = PositionalEncoding(d_model, tar_seq_len, dropout)

    encoder_blocks = []
    for _ in range(N):
        encoder_self_attention_block = MultiHeadAttention(d_model, h, dropout)
        feed_forward_block = FeedForwardBlock(d_model, dff, dropout)
        encoder_block = EncoderBlock(encoder_self_attention_block, feed_forward_block, dropout)
        encoder_blocks.append(encoder_block)


    decoder_blocks = []
    for _ in range(N):
        decoder_self_attention_block = MultiHeadAttention(d_model, h, dropout)
        decoder_cross_attention_block = MultiHeadAttention(d_model, h, dropout)
        feed_forward_block = FeedForwardBlock(d_model, dff, dropout)
        decoder_block = DecoderBlock(decoder_self_attention_block, decoder_cross_attention_block, feed_forward_block, dropout)
        decoder_blocks.append(decoder_block)

    # Create the encoder and decoder
    encoder = Encoder(nn.ModuleList(encoder_blocks))
    decoder = Decoder(nn.ModuleList(decoder_blocks))
    
    # Create the projection layer
    projection_layer = ProjectionLayer(d_model, tar_vocab_size)
    
    # Create the transformer
    transformer = Transformer(encoder, decoder, src_emd, tar_emd, src_pos, tar_pos, projection_layer)
    
    # Initialize the parameters
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    
    return transformer