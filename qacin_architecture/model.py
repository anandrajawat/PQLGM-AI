"""Quantum-Aware Cryptographic Intelligence Network (QACIN).

Custom multi-branch, multi-task neural architecture for PQLGM-AI:
  Branch 1: Cryptographic Configuration Encoder (residual MLP)
  Branch 2: Temporal Threat Encoder (gated temporal / BiLSTM-compatible encoder)
  Branch 3: Quantum Exposure Encoder (residual MLP over Mosca/Shor/Grover features)
  Branch 4: Cross-Branch Feature Fusion & Optional Multi-Head Self-Attention
  Branch 5: Six Multi-Task Prediction Heads:
      - Head A: Cryptographic vulnerability classification (4 classes)
      - Head B: Anomaly detection (binary)
      - Head C: Quantum exposure classification (4 classes)
      - Head D: PQC migration prioritization (regression [0, 100])
      - Head E: Security risk score prediction (regression [0, 1])
      - Head F: Compliance control mapping (15 classes)

Supports clean ablation flags to disable any branch or attention layer.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class CryptoConfigEncoder(nn.Module):
    """Branch 1: Learns latent representations of cryptographic configurations."""

    def __init__(self, in_dim: int, embed_dim: int = 96, dropout: float = 0.15) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.res = ResidualBlock(embed_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.proj(x))


class TemporalThreatEncoder(nn.Module):
    """Branch 2: Encodes behavioral/event telemetry (accepts 2D vector or 3D sequence)."""

    def __init__(self, in_dim: int, embed_dim: int = 96, dropout: float = 0.15) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.seq_lstm = nn.LSTM(in_dim, embed_dim, num_layers=1, batch_first=True, bidirectional=False)
        self.static_proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = ResidualBlock(embed_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            out, _ = self.seq_lstm(x)
            h = out[:, -1, :]
        else:
            # Treat static telemetry vector as single-step representation
            h = self.static_proj(x)
        return self.res(h)


class QuantumExposureEncoder(nn.Module):
    """Branch 3: Encodes theoretical quantum threat parameters and Mosca lifetime margins."""

    def __init__(self, in_dim: int, embed_dim: int = 96, dropout: float = 0.15) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.res = ResidualBlock(embed_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.proj(x))


class QACIN(nn.Module):
    """Full Quantum-Aware Cryptographic Intelligence Network with ablation switches."""

    def __init__(
        self,
        crypto_dim: int,
        temporal_dim: int,
        quantum_dim: int,
        num_compliance_classes: int = 15,
        embed_dim: int = 96,
        num_heads: int = 4,
        dropout: float = 0.15,
        use_crypto: bool = True,
        use_temporal: bool = True,
        use_quantum: bool = True,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.use_crypto = use_crypto
        self.use_temporal = use_temporal
        self.use_quantum = use_quantum
        self.use_attention = use_attention
        self.embed_dim = embed_dim

        self.crypto_enc = CryptoConfigEncoder(crypto_dim, embed_dim, dropout) if use_crypto else None
        self.temporal_enc = TemporalThreatEncoder(temporal_dim, embed_dim, dropout) if use_temporal else None
        self.quantum_enc = QuantumExposureEncoder(quantum_dim, embed_dim, dropout) if use_quantum else None

        active_branches = sum([use_crypto, use_temporal, use_quantum])
        assert active_branches >= 1, "At least one branch must remain active."
        self.active_branches = active_branches

        if use_attention and active_branches >= 2:
            self.attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
            self.attn_norm = nn.LayerNorm(embed_dim)
        else:
            self.attn = None
            self.attn_norm = None

        fused_in = embed_dim * active_branches
        self.fusion = nn.Sequential(
            nn.Linear(fused_in, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        # Branch 5: Six Multi-Task Prediction Heads
        self.head_vuln = nn.Linear(128, 4)                          # Head A
        self.head_anomaly = nn.Linear(128, 2)                       # Head B
        self.head_qexp = nn.Linear(128, 4)                          # Head C
        self.head_priority = nn.Sequential(nn.Linear(128, 1))       # Head D ([0, 100])
        self.head_risk = nn.Sequential(nn.Linear(128, 1), nn.Sigmoid())  # Head E ([0, 1])
        self.head_compliance = nn.Linear(128, num_compliance_classes)    # Head F

    def forward(
        self,
        x_crypto: torch.Tensor,
        x_temporal: torch.Tensor,
        x_quantum: torch.Tensor,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        tokens = []
        if self.crypto_enc is not None:
            tokens.append(self.crypto_enc(x_crypto))
        if self.temporal_enc is not None:
            tokens.append(self.temporal_enc(x_temporal))
        if self.quantum_enc is not None:
            tokens.append(self.quantum_enc(x_quantum))

        attn_weights = None
        if self.attn is not None and len(tokens) >= 2:
            seq = torch.stack(tokens, dim=1)  # (B, n_branches, D)
            attn_out, attn_weights = self.attn(seq, seq, seq, need_weights=return_attention)
            seq = self.attn_norm(seq + attn_out)
            fused = self.fusion(seq.reshape(seq.size(0), -1))
        else:
            fused = self.fusion(torch.cat(tokens, dim=-1))

        out = {
            "vuln_logits": self.head_vuln(fused),
            "anomaly_logits": self.head_anomaly(fused),
            "qexp_logits": self.head_qexp(fused),
            "priority": self.head_priority(fused).squeeze(-1),
            "risk": self.head_risk(fused).squeeze(-1),
            "compliance_logits": self.head_compliance(fused),
        }
        if return_attention and attn_weights is not None:
            out["attention_weights"] = attn_weights
        return out
