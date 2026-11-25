from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn


class KerasTextTokenizer:
    """
    Tokenizador PyTorch compatível 1:1 com tf.keras.layers.TextVectorization
    (standardize='lower_and_strip_punctuation', output_mode='int').
    """

    def __init__(self, vocab_path: Path) -> None:
        if not vocab_path.exists():
            raise FileNotFoundError(
                f"Arquivo de vocabulário não encontrado em: {vocab_path}. "
                "Execute Src/deep_learning/export_vocab.py primeiro."
            )
        data = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.vocabulary: List[str] = data["vocabulary"]
        self.sequence_length: int = int(data.get("sequence_length", 250))
        strip_regex = data.get(
            "strip_regex",
            r'[!"#$%&()\*\+,-\./:;<=>?@\[\\\]^_`{|}~\']',
        )
        self.strip_re = re.compile(strip_regex)
        self.word_to_idx: Dict[str, int] = {w: i for i, w in enumerate(self.vocabulary)}
        self.unk_index: int = self.word_to_idx.get("[UNK]", 1)

    def encode(self, text: str) -> torch.Tensor:
        """Codifica um texto em tensor [1, sequence_length] de índices inteiros."""
        clean = self.strip_re.sub("", (text or "").lower())
        tokens = clean.split()[: self.sequence_length]
        ids = np.zeros((1, self.sequence_length), dtype=np.int64)
        for pos, tok in enumerate(tokens):
            ids[0, pos] = self.word_to_idx.get(tok, self.unk_index)
        return torch.from_numpy(ids)

    def encode_with_spans(
        self, text: str
    ) -> Tuple[torch.Tensor, List[Tuple[int, int, int, str]]]:
        """
        Codifica o texto preservando os offsets (pos_idx, start, end, raw_word)
        para mapeamento exato de saliência XAI no corpo original do e-mail.
        """
        ids = np.zeros((1, self.sequence_length), dtype=np.int64)
        spans: List[Tuple[int, int, int, str]] = []
        pos_idx = 0

        for match in re.finditer(r"\S+", text or ""):
            if pos_idx >= self.sequence_length:
                break
            raw = match.group(0)
            clean = self.strip_re.sub("", raw.lower())
            if not clean:
                continue
            ids[0, pos_idx] = self.word_to_idx.get(clean, self.unk_index)
            spans.append((pos_idx, match.start(), match.end(), raw))
            pos_idx += 1

        return torch.from_numpy(ids), spans


class RecurrentPhishingModel(nn.Module):
    """
    Reconstrução em PyTorch das arquiteturas Keras LSTM / BiLSTM (texto puro e híbrido social)
    carregando diretamente os pesos treinados dos arquivos HDF5 (.keras).
    """

    def __init__(
        self,
        h5_path: Path,
        bidirectional: bool = False,
        has_social: bool = False,
    ) -> None:
        super().__init__()
        if not h5_path.exists():
            raise FileNotFoundError(f"Arquivo de modelo Deep Learning não encontrado: {h5_path}")

        self.bidirectional = bidirectional
        self.has_social = has_social

        with h5py.File(str(h5_path), "r") as f:
            mw = f["model_weights"]
            emb_w = mw["embedding"]["embedding"]["embeddings:0"][:]
            self.embedding = nn.Embedding(emb_w.shape[0], emb_w.shape[1], padding_idx=0)
            self.embedding.weight.data.copy_(torch.from_numpy(emb_w))

            if bidirectional:
                fwd_group = mw["bilstm"]["bilstm"]["forward_lstm"]
                fwd_cell = fwd_group[list(fwd_group.keys())[0]]
                bwd_group = mw["bilstm"]["bilstm"]["backward_lstm"]
                bwd_cell = bwd_group[list(bwd_group.keys())[0]]
                hidden_dim = int(fwd_cell["kernel:0"].shape[1] // 4)
                self.rnn = nn.LSTM(
                    emb_w.shape[1],
                    hidden_dim,
                    batch_first=True,
                    bidirectional=True,
                )
                self._load_lstm_direction(fwd_cell, reverse=False)
                self._load_lstm_direction(bwd_cell, reverse=True)
            else:
                lstm_group = mw["lstm"]["lstm"]
                cell = lstm_group[list(lstm_group.keys())[0]]
                hidden_dim = int(cell["kernel:0"].shape[1] // 4)
                self.rnn = nn.LSTM(
                    emb_w.shape[1],
                    hidden_dim,
                    batch_first=True,
                    bidirectional=False,
                )
                self._load_lstm_direction(cell, reverse=False)

            if has_social:
                for layer_name in ("social_dense_1", "social_dense_2", "fused_dense"):
                    setattr(self, layer_name, self._load_dense_layer(mw, layer_name))

            self.prediction = self._load_dense_layer(mw, "prediction")

    def _load_lstm_direction(self, cell_group: h5py.Group, reverse: bool = False) -> None:
        suffix = "_reverse" if reverse else ""
        getattr(self.rnn, f"weight_ih_l0{suffix}").data.copy_(
            torch.from_numpy(cell_group["kernel:0"][:].T)
        )
        getattr(self.rnn, f"weight_hh_l0{suffix}").data.copy_(
            torch.from_numpy(cell_group["recurrent_kernel:0"][:].T)
        )
        getattr(self.rnn, f"bias_ih_l0{suffix}").data.copy_(
            torch.from_numpy(cell_group["bias:0"][:])
        )
        getattr(self.rnn, f"bias_hh_l0{suffix}").data.zero_()

    @staticmethod
    def _load_dense_layer(model_weights: h5py.Group, layer_name: str) -> nn.Linear:
        kernel = model_weights[layer_name][layer_name]["kernel:0"][:]
        bias = model_weights[layer_name][layer_name]["bias:0"][:]
        layer = nn.Linear(kernel.shape[0], kernel.shape[1])
        layer.weight.data.copy_(torch.from_numpy(kernel.T))
        layer.bias.data.copy_(torch.from_numpy(bias))
        return layer

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        social_features: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("input_ids ou inputs_embeds deve ser fornecido.")
            lengths = (input_ids != 0).sum(dim=1).clamp(min=1).cpu()
            emb = self.embedding(input_ids)
        else:
            emb = inputs_embeds
            if lengths is None:
                lengths = torch.full((emb.size(0),), emb.size(1), dtype=torch.long)
            else:
                lengths = lengths.clamp(min=1).cpu()

        packed = nn.utils.rnn.pack_padded_sequence(
            emb,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, (h_n, _) = self.rnn(packed)
        x_text = torch.cat([h_n[0], h_n[1]], dim=-1) if self.bidirectional else h_n[0]

        if self.has_social:
            if social_features is None:
                social_features = torch.zeros(
                    (emb.size(0), self.social_dense_1.in_features),
                    dtype=emb.dtype,
                    device=emb.device,
                )
            x_soc = torch.relu(self.social_dense_1(social_features))
            x_soc = torch.relu(self.social_dense_2(x_soc))
            x = torch.relu(self.fused_dense(torch.cat([x_text, x_soc], dim=-1)))
        else:
            x = x_text

        return self.prediction(x)
