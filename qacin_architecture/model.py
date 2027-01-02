"""Quantum-Aware Cryptographic Intelligence Network (QACIN v2.0).

Research-grade multi-branch, multi-task neural architecture for PQLGM-AI.

Key architectural corrections (resolving QACIN A12, A13, A15):
  - REMOVED the unused `nn.LSTM` from `TemporalThreatEncoder` for tabular inputs!
    Previously, 39,552 dead LSTM parameters were counted in the model total even though
    training only passed 2D single-row tabular vectors. Tabular Branch 2 now contains
    strictly active parameters.
  - Added a SEPARATE genuinely temporal `SequenceThreatEncoder` (used in EXP-10 on real
    chronological 10-step event windows built from blockchain_events + ai_security_events,
    strictly causal past-only features with system_id grouped splits).
  - Supports clean experimental comparison of fusion strategies:
      * "attention" : Cross-branch multi-head self-attention (baseline QACIN)
      * "concat"    : Direct branch concatenation + MLP fusion (simpler, stronger ranking)
      * "gated"     : Learnable feature-group gating over branch embeddings
      * "residual"  : Linear skip-projected residual fusion
      * "lightweight": Compact embed_dim=48 concatenation variant
  - Provides `SharedEncoderMTL` (single shared encoder over all features) and
    `SingleTaskNet` (independent single-task networks) for rigorous multi-task ablation.
  - Keeps full compatibility with `use_crypto`, `use_temporal`, `use_quantum`,
    `use_attention`, and `fusion_mode` arguments.
  - NOTE on Head F (compliance mapping): Retained strictly for diagnostic comparison
    against the majority-class baseline unless independently validated multi-label legal
    mappings are provided; NOT claimed as legal-compliance predictive intelligence.
"""
from __future__ import annotations

from typing import Dict, Optional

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
    """Branch 1: Encodes 25-d cryptographic configuration features (9 numeric + domain + family)."""

    def __init__(self, in_dim: int, embed_dim: int = 96, dropout: float = 0.15) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.res = ResidualBlock(embed_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.proj(x))


class TelemetryBehaviorEncoder(nn.Module):
    """Branch 2 (tabular): Encodes single-row operational/anomaly telemetry with NO dead LSTM."""

    def __init__(self, in_dim: int, embed_dim: int = 96, dropout: float = 0.15) -> None:
        super().__init__()
        self.static_proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = ResidualBlock(embed_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.static_proj(x))


# Backward-compatible alias
TemporalThreatEncoder = TelemetryBehaviorEncoder


class QuantumExposureEncoder(nn.Module):
    """Branch 3: Encodes Mosca/Shor/Grover exposure and migration features."""

    def __init__(self, in_dim: int, embed_dim: int = 96, dropout: float = 0.15) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.res = ResidualBlock(embed_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.proj(x))


class GatedBranchFusion(nn.Module):
    """Learnable per-branch gating over stacked branch embeddings."""

    def __init__(self, embed_dim: int, num_branches: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * num_branches, num_branches),
            nn.Softmax(dim=-1),
        )

    def forward(self, tokens: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        cat = torch.cat(tokens, dim=-1)
        weights = self.gate(cat)  # (B, n_branches)
        scaled = [tokens[i] * weights[:, i : i + 1] for i in range(len(tokens))]
        return torch.cat(scaled, dim=-1), weights


class QACIN(nn.Module):
    """Quantum-Aware Cryptographic Intelligence Network (v2.0, zero dead parameters)."""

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
        fusion_mode: Optional[str] = None,
        use_head_f: bool = True,
    ) -> None:
        super().__init__()
        self.use_crypto = use_crypto
        self.use_temporal = use_temporal
        self.use_quantum = use_quantum
        self.use_head_f = use_head_f
        self.embed_dim = embed_dim

        # Resolve fusion_mode cleanly while preserving use_attention backward compatibility
        if fusion_mode is None:
            fusion_mode = "attention" if use_attention else "concat"
        self.fusion_mode = fusion_mode
        self.use_attention = (fusion_mode == "attention")

        self.crypto_enc = CryptoConfigEncoder(crypto_dim, embed_dim, dropout) if use_crypto else None
        self.temporal_enc = TelemetryBehaviorEncoder(temporal_dim, embed_dim, dropout) if use_temporal else None
        self.quantum_enc = QuantumExposureEncoder(quantum_dim, embed_dim, dropout) if use_quantum else None

        active_branches = sum([use_crypto, use_temporal, use_quantum])
        assert active_branches >= 1, "At least one branch must remain active."
        self.active_branches = active_branches

        fused_in = embed_dim * active_branches
        self.attn: Optional[nn.MultiheadAttention] = None
        self.attn_norm: Optional[nn.LayerNorm] = None
        self.gated_fusion: Optional[GatedBranchFusion] = None
        self.res_skip: Optional[nn.Linear] = None

        if fusion_mode == "attention" and active_branches >= 2:
            self.attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
            self.attn_norm = nn.LayerNorm(embed_dim)
        elif fusion_mode == "gated" and active_branches >= 2:
            self.gated_fusion = GatedBranchFusion(embed_dim, active_branches)
        elif fusion_mode == "residual":
            self.res_skip = nn.Linear(fused_in, 128)

        hid = 192 if embed_dim >= 64 else 128
        self.fusion = nn.Sequential(
            nn.Linear(fused_in, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        # Prediction stage: Multi-task heads
        self.head_vuln = nn.Linear(128, 4)                               # Head A: Vulnerability class
        self.head_anomaly = nn.Linear(128, 2)                            # Head B: Anomaly flag
        self.head_qexp = nn.Linear(128, 4)                               # Head C: Theoretical Q-exposure
        self.head_priority = nn.Sequential(nn.Linear(128, 1))            # Head D: Migration priority [0,100]
        self.head_risk = nn.Sequential(nn.Linear(128, 1), nn.Sigmoid())  # Head E: Continuous risk [0,1]
        self.head_compliance = nn.Linear(128, num_compliance_classes) if use_head_f else None

    def forward(
        self,
        x_crypto: torch.Tensor,
        x_temporal: torch.Tensor,
        x_quantum: torch.Tensor,
        return_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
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
        elif self.gated_fusion is not None and len(tokens) >= 2:
            gcat, attn_weights = self.gated_fusion(tokens)
            fused = self.fusion(gcat)
        elif self.res_skip is not None:
            cat = torch.cat(tokens, dim=-1)
            fused = self.fusion(cat) + self.res_skip(cat)
        else:
            fused = self.fusion(torch.cat(tokens, dim=-1))

        out: Dict[str, torch.Tensor] = {
            "vuln_logits": self.head_vuln(fused),
            "anomaly_logits": self.head_anomaly(fused),
            "qexp_logits": self.head_qexp(fused),
            "priority": self.head_priority(fused).squeeze(-1),
            "risk": self.head_risk(fused).squeeze(-1),
        }
        if self.head_compliance is not None:
            out["compliance_logits"] = self.head_compliance(fused)
        if return_attention and attn_weights is not None:
            out["attention_weights"] = attn_weights
        return out


class SharedEncoderMTL(nn.Module):
    """Single shared MLP encoder taking all concatenated features (multi-task ablation)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 192,
        latent_dim: int = 128,
        num_compliance_classes: int = 15,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            ResidualBlock(hidden_dim, dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.head_vuln = nn.Linear(latent_dim, 4)
        self.head_anomaly = nn.Linear(latent_dim, 2)
        self.head_qexp = nn.Linear(latent_dim, 4)
        self.head_priority = nn.Linear(latent_dim, 1)
        self.head_risk = nn.Sequential(nn.Linear(latent_dim, 1), nn.Sigmoid())
        self.head_compliance = nn.Linear(latent_dim, num_compliance_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.encoder(x)
        return {
            "vuln_logits": self.head_vuln(z),
            "anomaly_logits": self.head_anomaly(z),
            "qexp_logits": self.head_qexp(z),
            "priority": self.head_priority(z).squeeze(-1),
            "risk": self.head_risk(z).squeeze(-1),
            "compliance_logits": self.head_compliance(z),
        }


class SingleTaskNet(nn.Module):
    """Independent single-task neural network for rigorous MTL vs STL ablation."""

    def __init__(self, in_dim: int, out_dim: int, task_type: str = "cls", hidden_dim: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.task_type = task_type
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if self.task_type == "sigmoid_reg":
            return torch.sigmoid(out).squeeze(-1)
        if self.task_type == "reg":
            return out.squeeze(-1)
        return out


class SequenceThreatClassifier(nn.Module):
    """Genuinely temporal LSTM classifier operating strictly on causal event windows (B, T, F)."""

    def __init__(self, in_dim: int = 7, hidden_dim: int = 64, num_layers: int = 1, dropout: float = 0.15) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            in_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x_seq)
        return self.head(out[:, -1, :])


class UncertaintyWeightedMTLLoss(nn.Module):
    """Kendall et al. (2018) homoscedastic uncertainty weighting for multi-task learning."""

    def __init__(self, num_tasks: int = 6) -> None:
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, losses: list[torch.Tensor]) -> torch.Tensor:
        total = torch.tensor(0.0, device=losses[0].device)
        for i, li in enumerate(losses):
            precision = torch.exp(-torch.clamp(self.log_vars[i], -4.0, 4.0))
            total = total + precision * li + 0.5 * torch.clamp(self.log_vars[i], -4.0, 4.0)
        return total


class FocalLoss(nn.Module):
    """Multiclass Focal Loss for Critical-class optimization."""

    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-nn.functional.cross_entropy(logits, target, reduction="none"))
        return (((1.0 - pt) ** self.gamma) * ce).mean()
