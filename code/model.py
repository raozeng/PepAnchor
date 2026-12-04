#!/usr/bin/env python3
"""PepAnchor architecture, ablation variants, sequence baselines, and losses.

Default PepAnchor (`InterfaceModel` / `PepAnchor`):
  - Input: frozen ESM-2 1280-d residue embeddings + 8-d physicochemical traits
    (with an optional local sequence bridge when no ESM-2 cache is supplied)
  - Shared projection: Linear(1288 -> 128) + LayerNorm(128) + GELU
  - Parallel 4-head reciprocal cross-attention (dropout = 0.15)
  - Linear dual-chain binding-site heads
  - Pre-sigmoid site-logit-guided masked-softmax pooling over peptide and
    overlapping 256/192 sliding receptor windows
  - 512-d interaction fusion [p_w || q* || p_w*q* || |p_w - q*|]
  - Attention-based MIL window selector (Ilse et al., 2018) and classifier
  - Trainable parameters (default ESM-2 mode): 429,700
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

AMINO_ACID_VOCAB_SIZE = 25
PAD_IDX = 25
PHYSCHEM_DIM = 8

SITE_HEAD_ALIASES = {
    "linear": "linear_baseline",
    "linear_baseline": "linear_baseline",
    "pointwise_k1": "pointwise_k1",
    "residual_k1": "pointwise_k1",
    "local_cnn_k5": "local_cnn_k5",
    "residual_k5": "local_cnn_k5",
}

MATCHING_ARM_ALIASES = {
    "none": "baseline",
    "baseline": "baseline",
    "ordinary": "ordinary_residual",
    "ordinary_residual": "ordinary_residual",
    "uot": "uot_residual",
    "uot_residual": "uot_residual",
    "uot_scalar": "uot_residual",
}

# Ablation and negative-control preset configurations
ABLATION_PRESETS: Dict[str, dict] = {
    "full_model": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "auxiliary_mode": "aligned",
        "auxiliary_labels": "real",
        "netsurfp3_adapter": False,
    },
    "wo_module1_prefix510": {
        "full_protein": False,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    "wo_module2_site_loss": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.0,
        "peptide_site_weight": 0.0,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    "wo_module2_sites": {
        "full_protein": True,
        "attention": True,
        "site_pool": False,
        "physicochemical": True,
        "protein_site_weight": 0.0,
        "peptide_site_weight": 0.0,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    "wo_module2_site_pool": {
        "full_protein": True,
        "attention": True,
        "site_pool": False,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    "wo_module2_pool_baseline": {
        "full_protein": True,
        "attention": False,
        "site_pool": False,
        "physicochemical": True,
        "protein_site_weight": 0.0,
        "peptide_site_weight": 0.0,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    "wo_module3_window_mean": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mean",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    "wo_physchem": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": False,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    # Pre-registered negative controls
    "stage_b_p2_k1": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "pointwise_k1",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    "stage_b_p2_k5": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "local_cnn_k5",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    "stage_b_p3_gamma05": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 0.5,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    "stage_b_p3_gamma00": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 0.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    "aux_kd_aligned": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.05,
        "auxiliary_mode": "aligned",
        "auxiliary_labels": "real",
        "netsurfp3_adapter": False,
    },
    "aux_kd_shuffled": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.05,
        "auxiliary_mode": "aligned",
        "auxiliary_labels": "shuffled",
        "netsurfp3_adapter": False,
    },
    "netsurfp3_real": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "baseline",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": True,
    },
    "uot_scalar_residual": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "uot_residual",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
    "uot_ordinary_residual": {
        "full_protein": True,
        "attention": True,
        "site_pool": True,
        "physicochemical": True,
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "window_readout": "mil",
        "site_head": "linear_baseline",
        "site_pos_gamma": 1.0,
        "matching_residual": "ordinary_residual",
        "auxiliary_weight": 0.0,
        "netsurfp3_adapter": False,
    },
}


# Masking and numerical helpers

def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """AMP-safe masked softmax computed in float32."""
    logits_f = logits.float()
    neg_inf = torch.finfo(logits_f.dtype).min
    weights = logits_f.masked_fill(~mask, neg_inf).softmax(dim=dim)
    weights = weights.masked_fill(~mask, 0.0)
    return weights.to(logits.dtype)


def masked_logsumexp(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Padding-invariant logsumexp over valid positions along dim."""
    if dim < 0:
        dim += logits.ndim
    logits_f = logits.float()
    neg_inf = torch.finfo(logits_f.dtype).min
    masked = logits_f.masked_fill(~mask, neg_inf)
    max_val = masked.max(dim=dim, keepdim=True).values.detach()
    max_val = torch.where(torch.isfinite(max_val), max_val, torch.zeros_like(max_val))
    safe_shifted = torch.where(mask, logits_f - max_val, torch.zeros_like(logits_f))
    exp_sum = torch.where(mask, torch.exp(safe_shifted), torch.zeros_like(logits_f)).sum(dim=dim, keepdim=True)
    out = max_val + torch.log(exp_sum.clamp(min=1e-12))
    out = torch.where(mask.any(dim=dim, keepdim=True), out, torch.zeros_like(out))
    out = out.to(logits.dtype)
    return out if keepdim else out.squeeze(dim)


def masked_topk_mean(values: torch.Tensor, mask: torch.Tensor, k: int, dim: int = -1) -> torch.Tensor:
    """Padding-invariant mean of up to k largest valid values along dim."""
    if dim < 0:
        dim += values.ndim
    values_f = values.float()
    neg_inf = torch.finfo(values_f.dtype).min
    masked = values_f.masked_fill(~mask, neg_inf)
    actual_k = min(k, values_f.shape[dim])
    top_vals, _ = masked.topk(actual_k, dim=dim)
    valid_top = top_vals > (neg_inf * 0.5)
    safe_vals = torch.where(valid_top, top_vals, torch.zeros_like(top_vals))
    denom = valid_top.sum(dim=dim, keepdim=True).clamp(min=1).to(values_f.dtype)
    return (safe_vals.sum(dim=dim, keepdim=True) / denom).to(values.dtype)


# Local sequence encoder fallback (used when no precomputed ESM-2 cache is passed)

class SequenceEmbeddingBridge(nn.Module):
    """Self-contained local-context AA sequence encoder when ESM-2 cache is not supplied."""

    def __init__(self, out_dim: int = 1280, embed_dim: int = 64, vocab_size: int = AMINO_ACID_VOCAB_SIZE + 1):
        super().__init__()
        self.out_dim = out_dim
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.conv1 = nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.to_out = nn.Linear(embed_dim, out_dim)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(-1).float()
        x = self.embedding(tokens) * valid
        h = self.conv1(x.transpose(1, 2)).transpose(1, 2) * valid
        x = (x + F.gelu(self.norm1(h))) * valid
        h = self.conv2(x.transpose(1, 2)).transpose(1, 2) * valid
        x = (x + F.gelu(self.norm2(h))) * valid
        return self.to_out(x) * valid


# Optional negative-control modules (disabled in default PepAnchor)

class MaskedSiteResidualHead(nn.Module):
    """Zero-gated masked 1D-CNN or pointwise MLP site residual head.

    Uses zero-initialized scalar gate beta (tanh(beta) = 0 at init) and explicit
    padding masks before and after convolution, with no dropout layers.
    """

    def __init__(self, hidden_dim: int = 128, bottleneck_dim: int = 32, kernel_size: int = 5):
        super().__init__()
        if kernel_size not in (1, 5):
            raise ValueError(f"Unsupported kernel_size for MaskedSiteResidualHead: {kernel_size}")
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.kernel_size = kernel_size
        padding = kernel_size // 2

        self.in_proj = nn.Linear(hidden_dim, bottleneck_dim)
        self.in_norm = nn.LayerNorm(bottleneck_dim)
        self.act = nn.GELU()
        self.conv = nn.Conv1d(bottleneck_dim, bottleneck_dim, kernel_size=kernel_size, padding=padding)
        self.conv_norm = nn.LayerNorm(bottleneck_dim)
        self.out_proj = nn.Linear(bottleneck_dim, 1)
        self.beta = nn.Parameter(torch.zeros(()))

    def forward_residual(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(-1).to(x.dtype)
        h = self.in_proj(x * valid)
        h = self.act(self.in_norm(h)) * valid
        c = self.conv(h.transpose(1, 2)).transpose(1, 2) * valid
        c = self.act(self.conv_norm(c)) * valid
        return self.out_proj(c).squeeze(-1) * mask.to(x.dtype)

    def forward(self, x: torch.Tensor, base_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not self.beta.requires_grad and float(self.beta.detach().item()) == 0.0:
            return base_logits
        return base_logits + torch.tanh(self.beta) * self.forward_residual(x, mask)


def make_site_residual_head(hidden_dim: int, arm: str, seed: int = 42) -> MaskedSiteResidualHead:
    canon = SITE_HEAD_ALIASES.get(arm, arm)
    if canon not in ("pointwise_k1", "local_cnn_k5"):
        raise ValueError(f"Invalid site residual head arm: {arm}")
    kernel_size = 1 if canon == "pointwise_k1" else 5
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.set_rng_state(torch.Generator(device="cpu").manual_seed(int(seed)).get_state())
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        return MaskedSiteResidualHead(hidden_dim=hidden_dim, bottleneck_dim=32, kernel_size=kernel_size)


class MatchingResidualModule(nn.Module):
    """Five-step log-domain Sinkhorn UOT or ordinary softmax matching residual head.

    Applies z_final = z_base + tanh(alpha) * z_match with alpha initialized to 0.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        readout_dim: int = 32,
        arm: str = "uot_residual",
        sinkhorn_steps: int = 5,
        gate_mode: str = "scalar",
    ):
        super().__init__()
        canon = MATCHING_ARM_ALIASES.get(arm, arm)
        if canon not in ("ordinary_residual", "uot_residual"):
            raise ValueError(f"Invalid matching residual arm: {arm}")
        if gate_mode not in ("scalar", "pair_conditioned"):
            raise ValueError(f"Invalid matching gate_mode: {gate_mode}")
        self.arm = canon
        self.gate_mode = gate_mode
        self.hidden_dim = hidden_dim
        self.sinkhorn_steps = sinkhorn_steps

        self.match_p = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.match_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.pair_bias = nn.Parameter(torch.zeros(()))
        self.raw_eps = nn.Parameter(torch.tensor(-0.2))
        self.raw_tau_p = nn.Parameter(torch.tensor(-0.2))
        self.raw_tau_q = nn.Parameter(torch.tensor(-0.2))

        self.readout_head = nn.Sequential(
            nn.Linear(6, readout_dim),
            nn.LayerNorm(readout_dim),
            nn.GELU(),
            nn.Linear(readout_dim, 1),
        )
        self.alpha = nn.Parameter(torch.zeros(()))
        self.pair_gate = (
            nn.Sequential(
                nn.Linear(hidden_dim * 4, readout_dim),
                nn.LayerNorm(readout_dim),
                nn.GELU(),
                nn.Linear(readout_dim, 1),
            )
            if gate_mode == "pair_conditioned"
            else None
        )
        if self.pair_gate is not None:
            nn.init.zeros_(self.pair_gate[-1].weight)
            nn.init.zeros_(self.pair_gate[-1].bias)

        if self.arm == "ordinary_residual":
            self.raw_tau_p.requires_grad_(False)
            self.raw_tau_q.requires_grad_(False)

    def temperature_and_relaxation(self):
        eps = F.softplus(self.raw_eps) + 0.1
        tau_p = F.softplus(self.raw_tau_p) + 0.05
        tau_q = F.softplus(self.raw_tau_q) + 0.05
        rho_p = tau_p / (tau_p + eps)
        rho_q = tau_q / (tau_q + eps)
        return eps, tau_p, tau_q, rho_p, rho_q

    def compute_matching(self, p: torch.Tensor, q: torch.Tensor, p_mask: torch.Tensor, q_mask: torch.Tensor):
        p_valid = p_mask.to(p.dtype)
        q_valid = q_mask.to(q.dtype)
        pair_bool = p_mask.unsqueeze(2) & q_mask.unsqueeze(1)
        pair_valid = pair_bool.to(p.dtype)

        p_masked = p * p_valid.unsqueeze(-1)
        q_masked = q * q_valid.unsqueeze(-1)

        n_p = p_valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
        n_q = q_valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
        log_a = -torch.log(n_p)
        log_b = -torch.log(n_q)

        d_scale = math.sqrt(self.hidden_dim)
        raw_scores = torch.einsum("bid,bjd->bij", self.match_p(p_masked), self.match_q(q_masked)) / d_scale + self.pair_bias
        scores = 10.0 * torch.tanh(raw_scores / 10.0)
        eps, _, _, rho_p, rho_q = self.temperature_and_relaxation()
        scaled = (scores / eps).float()

        if self.arm == "ordinary_residual":
            a_pq = masked_softmax(scaled, q_mask.unsqueeze(1), dim=-1) * p_valid.float().unsqueeze(2)
            a_qp = masked_softmax(scaled, p_mask.unsqueeze(2), dim=1) * q_valid.float().unsqueeze(1)
            transport = 0.5 * (a_pq / n_p.float().unsqueeze(2) + a_qp / n_q.float().unsqueeze(1)) * pair_valid.float()
        else:
            u = torch.zeros_like(p[:, :, 0], dtype=torch.float32)
            v = torch.zeros_like(q[:, :, 0], dtype=torch.float32)
            q_mask_row = q_mask.unsqueeze(1)
            p_mask_col = p_mask.unsqueeze(2)
            log_af = log_a.float()
            log_bf = log_b.float()
            rho_pf = rho_p.float()
            rho_qf = rho_q.float()
            pv_f = p_valid.float()
            qv_f = q_valid.float()
            for _ in range(self.sinkhorn_steps):
                lse_p = log_bf + masked_logsumexp(scaled + v.unsqueeze(1), q_mask_row, dim=-1)
                u = (-rho_pf * lse_p) * pv_f
                lse_q = log_af + masked_logsumexp(scaled + u.unsqueeze(2), p_mask_col, dim=1)
                v = (-rho_qf * lse_q) * qv_f
            log_t = log_af.unsqueeze(2) + log_bf.unsqueeze(1) + scaled + u.unsqueeze(2) + v.unsqueeze(1)
            safe_log_t = torch.where(pair_bool, log_t.clamp(min=-40.0, max=20.0), torch.zeros_like(log_t))
            transport = torch.where(pair_bool, torch.exp(safe_log_t), torch.zeros_like(log_t))

        transport = transport.to(p.dtype)
        m_p = transport.sum(dim=-1) * p_valid
        m_q = transport.sum(dim=1) * q_valid
        return scores, transport, m_p, m_q, n_p, n_q

    def forward(
        self,
        p: torch.Tensor,
        q: torch.Tensor,
        p_mask: torch.Tensor,
        q_mask: torch.Tensor,
        selector: torch.Tensor,
        window_mask: torch.Tensor,
        window_size: int = 256,
        window_stride: int = 192,
    ) -> torch.Tensor:
        scores, transport, m_p, m_q, n_p, n_q = self.compute_matching(p, q, p_mask, q_mask)
        total_mass = transport.sum(dim=(1, 2)).unsqueeze(-1)
        log_total_mass = torch.log(total_mass.clamp(min=1e-6))
        m_hat_p = n_p * m_p
        m_hat_q = n_q * m_q
        q_peak_marginal = masked_topk_mean(m_hat_q, q_mask, k=4, dim=-1)

        win_stats = []
        for start in range(0, p.shape[1], window_stride):
            end = min(start + window_size, p.shape[1])
            mask = p_mask[:, start:end]
            mask_f = mask.to(p.dtype)
            n_w = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

            win_t = transport[:, start:end, :]
            win_s = scores[:, start:end, :]
            pair_w_mask = (mask.unsqueeze(2) & q_mask.unsqueeze(1)).flatten(1)

            win_mass = win_t.sum(dim=(1, 2)).unsqueeze(-1)
            win_mass_density = (n_p / n_w) * win_mass
            win_expected_compat = (win_t * win_s).sum(dim=(1, 2)).unsqueeze(-1) / win_mass.clamp(min=1e-8)
            win_peak_p = masked_topk_mean(m_hat_p[:, start:end], mask, k=8, dim=-1)
            win_top_compat = masked_topk_mean(win_s.flatten(1), pair_w_mask, k=8, dim=-1)

            stat_vec = torch.cat(
                [
                    log_total_mass,
                    win_mass_density,
                    win_expected_compat,
                    win_peak_p,
                    q_peak_marginal,
                    win_top_compat,
                ],
                dim=-1,
            )
            win_stats.append(stat_vec)

        stacked_stats = torch.stack(win_stats, dim=1)
        win_scores = self.readout_head(stacked_stats).squeeze(-1) * window_mask.to(p.dtype)
        return (selector.detach() * win_scores).sum(dim=-1)


def make_interaction_module(
    hidden_dim: int,
    arm: str,
    seed: int = 42,
    gate_mode: str = "scalar",
) -> MatchingResidualModule:
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.set_rng_state(torch.Generator(device="cpu").manual_seed(int(seed)).get_state())
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        return MatchingResidualModule(hidden_dim=hidden_dim, arm=arm, gate_mode=gate_mode)


def make_monomeric_structure_adapter(
    hidden_dim: int = 128,
    struct_dim: int = 5,
    seed: int = 42,
) -> "MonomericStructureAdapter":
    """CPU/CUDA RNG-stream-isolated factory for the 5-channel NetSurfP-3.0 residual adapter."""
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.set_rng_state(torch.Generator(device="cpu").manual_seed(int(seed)).get_state())
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        return MonomericStructureAdapter(hidden_dim=hidden_dim, struct_dim=struct_dim)


class MonomericStructureAdapter(nn.Module):
    """NetSurfP-3.0 five-channel (RSA, SS3, disorder) zero-gated residual adapter."""

    def __init__(self, hidden_dim: int = 128, struct_dim: int = 5):
        super().__init__()
        self.struct_proj = nn.Linear(struct_dim, hidden_dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _derive_local_monomer_proxy(p_phys: torch.Tensor, p_mask: torch.Tensor) -> torch.Tensor:
        """Deterministic 5-ch local window summary if external NetSurfP-3.0 cache is absent."""
        valid = p_mask.unsqueeze(-1).to(p_phys.dtype)
        # Extract hydropathy, charge, aromatic, polar, flex/proline -> smooth over 7-aa window
        raw5 = torch.stack(
            [
                -p_phys[..., 0],  # solvent exposure proxy (inverse hydropathy)
                p_phys[..., 1].abs(),  # charged/disorder proxy
                p_phys[..., 2],  # aromatic core propensity
                p_phys[..., 3],  # polar coil propensity
                p_phys[..., 4] + p_phys[..., 5],  # turn/flexibility (G+P)
            ],
            dim=-1,
        ) * valid
        smooth = F.avg_pool1d(raw5.transpose(1, 2), kernel_size=7, stride=1, padding=3).transpose(1, 2)
        return smooth * valid

    def forward(
        self,
        h: torch.Tensor,
        p_phys: torch.Tensor,
        p_mask: torch.Tensor,
        struct_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s = struct_feats if struct_feats is not None else self._derive_local_monomer_proxy(p_phys, p_mask)
        return h + torch.tanh(self.gate) * self.struct_proj(s) * p_mask.unsqueeze(-1).to(h.dtype)


# PepAnchor model

class PepAnchor(nn.Module):
    """Interface-Anchored Full-Length Protein-Peptide Interaction Network (PepAnchor / InterfaceModel)."""

    def __init__(
        self,
        input_dim: int = 1280,
        hidden_dim: int = 128,
        heads: int = 4,
        dropout: float = 0.15,
        attention: bool = True,
        site_pool: bool = True,
        physicochemical: bool = True,
        window_size: int = 256,
        window_stride: int = 192,
        window_readout: str = "mil",
        site_head: str = "linear_baseline",
        site_head_seed: int = 42,
        matching_residual: str = "baseline",
        matching_seed: int = 42,
        matching_gate_mode: str = "scalar",
        auxiliary_enabled: bool = False,
        netsurfp3_adapter: bool = False,
        use_esm_cache: bool = True,
        token_embed_dim: int = 64,
    ):
        super().__init__()
        if hidden_dim % heads or not 1 <= window_stride <= window_size:
            raise ValueError("Invalid head dimension or window settings")
        if window_readout not in ("mil", "mean"):
            raise ValueError(f"Unsupported window_readout: {window_readout}")

        canon_site_head = SITE_HEAD_ALIASES.get(site_head, site_head)
        if canon_site_head not in ("linear_baseline", "pointwise_k1", "local_cnn_k5"):
            raise ValueError(f"Unsupported site_head: {site_head}")

        canon_matching = MATCHING_ARM_ALIASES.get(matching_residual, matching_residual)
        if canon_matching not in ("baseline", "ordinary_residual", "uot_residual"):
            raise ValueError(f"Unsupported matching_residual: {matching_residual}")

        self.settings = dict(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            heads=heads,
            dropout=dropout,
            attention=attention,
            site_pool=site_pool,
            physicochemical=physicochemical,
            window_size=window_size,
            window_stride=window_stride,
            window_readout=window_readout,
            site_head=canon_site_head,
            site_head_seed=site_head_seed,
            matching_residual=canon_matching,
            matching_seed=matching_seed,
            auxiliary_enabled=auxiliary_enabled,
            netsurfp3_adapter=netsurfp3_adapter,
            use_esm_cache=use_esm_cache,
            token_embed_dim=token_embed_dim,
        )
        self.task_capabilities = {"binary": True, "protein_site": True, "peptide_site": True}
        self.max_protein_len: Optional[int] = None

        # Optional token encoder when external ESM-2 embeddings are not provided
        self.token_bridge: Optional[SequenceEmbeddingBridge] = (
            None if use_esm_cache else SequenceEmbeddingBridge(out_dim=input_dim, embed_dim=token_embed_dim)
        )

        # Core PepAnchor layers (429,700 trainable parameters in default ESM-2 mode)
        self.projection = nn.Sequential(
            nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.p_to_q = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.q_to_p = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.p_norm = nn.LayerNorm(hidden_dim)
        self.q_norm = nn.LayerNorm(hidden_dim)
        self.protein_site = nn.Linear(hidden_dim, 1)
        self.peptide_site = nn.Linear(hidden_dim, 1)
        self.window_selector = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.affinity_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Optional nonlinear site residual heads (disabled by default)
        if canon_site_head != "linear_baseline":
            self.protein_site_residual = make_site_residual_head(hidden_dim, canon_site_head, seed=site_head_seed + 101)
            self.peptide_site_residual = make_site_residual_head(hidden_dim, canon_site_head, seed=site_head_seed + 202)
        else:
            self.protein_site_residual = None
            self.peptide_site_residual = None

        # Optional Sinkhorn UOT / ordinary matching residual (disabled in default)
        if canon_matching != "baseline":
            self.interaction = make_interaction_module(
                hidden_dim, canon_matching, seed=matching_seed, gate_mode=matching_gate_mode
            )
        else:
            self.interaction = None

        # Optional NetSurfP-3.0 monomeric adapter (RNG-stream isolated; disabled by default)
        self.structure_adapter = (
            make_monomeric_structure_adapter(hidden_dim=hidden_dim, seed=matching_seed + 303)
            if netsurfp3_adapter
            else None
        )

        # Freeze auxiliary affinity head when unused
        if not attention:
            for module in (self.p_to_q, self.q_to_p, self.p_norm, self.q_norm):
                module.requires_grad_(False)
        if window_readout == "mean":
            self.window_selector.requires_grad_(False)
        if not auxiliary_enabled:
            self.affinity_head.requires_grad_(False)

    def _resolve_embeddings(
        self,
        p: Optional[torch.Tensor],
        q: Optional[torch.Tensor],
        p_tokens: Optional[torch.Tensor],
        q_tokens: Optional[torch.Tensor],
        p_mask: torch.Tensor,
        q_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if p is not None and q is not None:
            return p, q
        if self.token_bridge is None:
            raise ValueError(
                "Model initialized with use_esm_cache=True but batch does not contain precomputed 'p'/'q' embeddings."
            )
        if p_tokens is None or q_tokens is None:
            raise ValueError("Missing p_tokens/q_tokens for token_bridge encoding.")
        return self.token_bridge(p_tokens, p_mask), self.token_bridge(q_tokens, q_mask)

    def forward(
        self,
        p: Optional[torch.Tensor] = None,
        q: Optional[torch.Tensor] = None,
        p_phys: torch.Tensor = None,
        q_phys: torch.Tensor = None,
        p_mask: torch.Tensor = None,
        q_mask: torch.Tensor = None,
        p_tokens: Optional[torch.Tensor] = None,
        q_tokens: Optional[torch.Tensor] = None,
        p_struct: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict:
        if not torch.all(p_mask.any(-1)) or not torch.all(q_mask.any(-1)):
            raise ValueError("Every pair requires at least one residue on each side")

        p_emb, q_emb = self._resolve_embeddings(p, q, p_tokens, q_tokens, p_mask, q_mask)
        if not self.settings["physicochemical"]:
            p_phys = torch.zeros_like(p_phys)
            q_phys = torch.zeros_like(q_phys)

        p_h = self.projection(torch.cat([p_emb, p_phys], dim=-1))
        q_h = self.projection(torch.cat([q_emb, q_phys], dim=-1))

        if self.structure_adapter is not None:
            p_h = self.structure_adapter(p_h, p_phys, p_mask, struct_feats=p_struct)

        if self.settings["attention"]:
            pc = self.p_to_q(p_h, q_h, q_h, key_padding_mask=~q_mask, need_weights=False)[0]
            qc = self.q_to_p(q_h, p_h, p_h, key_padding_mask=~p_mask, need_weights=False)[0]
            p_h = self.p_norm(p_h + pc)
            q_h = self.q_norm(q_h + qc)

        p_site = self.protein_site(p_h).squeeze(-1)
        q_site = self.peptide_site(q_h).squeeze(-1)

        if self.protein_site_residual is not None and self.peptide_site_residual is not None:
            p_site = self.protein_site_residual(p_h, p_site, p_mask)
            q_site = self.peptide_site_residual(q_h, q_site, q_mask)

        qp = masked_softmax(q_site if self.settings["site_pool"] else torch.zeros_like(q_site), q_mask)
        q_global = torch.einsum("bq,bqd->bd", qp, q_h)

        # Sliding windows depend only on sequence positions, never on ground-truth site labels
        size, stride = self.settings["window_size"], self.settings["window_stride"]
        vectors, valid = [], []
        for start in range(0, p_h.shape[1], stride):
            end = min(start + size, p_h.shape[1])
            mask = p_mask[:, start:end]
            score = p_site[:, start:end] if self.settings["site_pool"] else torch.zeros_like(p_site[:, start:end])
            weight = masked_softmax(score, mask)
            pooled = torch.einsum("bl,bld->bd", weight, p_h[:, start:end])
            vectors.append(torch.cat([pooled, q_global, pooled * q_global, (pooled - q_global).abs()], dim=-1))
            valid.append(mask.any(-1))

        windows = torch.stack(vectors, dim=1)
        window_mask = torch.stack(valid, dim=1)

        if self.settings["window_readout"] == "mean":
            w_f = window_mask.to(windows.dtype)
            selector = w_f / w_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        else:
            selector = masked_softmax(self.window_selector(windows).squeeze(-1), window_mask)

        window_logits = self.classifier(windows).squeeze(-1)
        representation = torch.einsum("bw,bwd->bd", selector, windows)
        z_base = (selector * window_logits).sum(dim=-1)

        if self.interaction is None or (
            self.interaction.pair_gate is None
            and not self.interaction.alpha.requires_grad
            and float(self.interaction.alpha.detach().item()) == 0.0
        ):
            logits = z_base
        else:
            z_match = self.interaction(
                p_h, q_h, p_mask, q_mask, selector, window_mask,
                window_size=size, window_stride=stride,
            )
            if self.interaction.pair_gate is not None:
                gate_val = torch.tanh(self.interaction.pair_gate(representation).squeeze(-1))
            else:
                gate_val = torch.tanh(self.interaction.alpha)
            logits = z_base + gate_val * z_match

        return {
            "logits": logits,
            "affinity": self.affinity_head(representation).squeeze(-1),
            "protein_sites": p_site,
            "peptide_sites": q_site,
            "window_weights": selector,
            "window_mask": window_mask,
        }

    def shared_parameters(self) -> List[nn.Parameter]:
        return [
            p
            for name, p in self.named_parameters()
            if p.requires_grad and not name.startswith(("classifier.", "affinity_head."))
        ]


# Aliases for backward compatibility
FullPepMIL = PepAnchor
InterfaceModel = PepAnchor


# Sequence baseline models

class _BaseComparator(nn.Module):
    """Common input-bridge & masked-pooling utilities for runnable SOTA comparators."""

    def __init__(
        self,
        input_dim: int = 1280,
        hidden_dim: int = 128,
        use_esm_cache: bool = True,
        token_embed_dim: int = 64,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_esm_cache = use_esm_cache
        self.token_bridge: Optional[SequenceEmbeddingBridge] = (
            None if use_esm_cache else SequenceEmbeddingBridge(out_dim=input_dim, embed_dim=token_embed_dim)
        )
        self.settings = dict(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            use_esm_cache=use_esm_cache,
            token_embed_dim=token_embed_dim,
        )
        self.task_capabilities = {"binary": True, "protein_site": False, "peptide_site": False}
        self.max_protein_len: Optional[int] = None

    def _get_inputs(
        self,
        p: Optional[torch.Tensor],
        q: Optional[torch.Tensor],
        p_tokens: Optional[torch.Tensor],
        q_tokens: Optional[torch.Tensor],
        p_phys: torch.Tensor,
        q_phys: torch.Tensor,
        p_mask: torch.Tensor,
        q_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if p is not None and q is not None:
            pe, qe = p, q
        elif self.token_bridge is not None and p_tokens is not None and q_tokens is not None:
            pe = self.token_bridge(p_tokens, p_mask)
            qe = self.token_bridge(q_tokens, q_mask)
        else:
            raise ValueError("Missing both precomputed embeddings and token bridge inputs.")
        return torch.cat([pe, p_phys], dim=-1), torch.cat([qe, q_phys], dim=-1)

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = mask.unsqueeze(-1).to(x.dtype)
        return (x * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)

    @staticmethod
    def _masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        neg_inf = torch.finfo(xf.dtype).min
        m = mask.unsqueeze(-1)
        out = xf.masked_fill(~m, neg_inf).max(dim=1).values
        has_valid = mask.any(dim=1, keepdim=True)
        out = torch.where(has_valid, out, torch.zeros_like(out))
        return out.to(x.dtype)

    def shared_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


class UMPPIBaseline(_BaseComparator):
    """UMPPI-style multi-branch dual-chain attention comparator (<=679 aa prefix cap; 1:1:1 multi-task)."""

    def __init__(self, input_dim: int = 1280, hidden_dim: int = 128, heads: int = 4, dropout: float = 0.15, **kw):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, **kw)
        self.task_capabilities = {"binary": True, "protein_site": True, "peptide_site": True}
        self.max_protein_len = 679
        self.p_proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.q_proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.p_conv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.p_conv7 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3)
        self.q_conv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.p_norm1 = nn.LayerNorm(hidden_dim)
        self.q_norm1 = nn.LayerNorm(hidden_dim)
        self.cross_pq = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.cross_qp = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.p_norm2 = nn.LayerNorm(hidden_dim)
        self.q_norm2 = nn.LayerNorm(hidden_dim)
        self.prot_site_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))
        self.pep_site_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))
        self.pair_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, p=None, q=None, p_phys=None, q_phys=None, p_mask=None, q_mask=None, p_tokens=None, q_tokens=None, **kw):
        p_in, q_in = self._get_inputs(p, q, p_tokens, q_tokens, p_phys, q_phys, p_mask, q_mask)
        pm = p_mask.unsqueeze(-1).to(p_in.dtype)
        qm = q_mask.unsqueeze(-1).to(q_in.dtype)
        ph = self.p_proj(p_in) * pm
        qh = self.q_proj(q_in) * qm
        ph = self.p_norm1(ph + 0.5 * (self.p_conv3(ph.transpose(1, 2)) + self.p_conv7(ph.transpose(1, 2))).transpose(1, 2)) * pm
        qh = self.q_norm1(qh + self.q_conv3(qh.transpose(1, 2)).transpose(1, 2)) * qm
        pc = self.cross_pq(ph, qh, qh, key_padding_mask=~q_mask, need_weights=False)[0]
        qc = self.cross_qp(qh, ph, ph, key_padding_mask=~p_mask, need_weights=False)[0]
        ph = self.p_norm2(ph + pc) * pm
        qh = self.q_norm2(qh + qc) * qm
        p_site = self.prot_site_head(ph).squeeze(-1)
        q_site = self.pep_site_head(qh).squeeze(-1)
        p_mean = self._masked_mean(ph, p_mask)
        q_mean = self._masked_mean(qh, q_mask)
        pair_vec = torch.cat([p_mean, q_mean, p_mean * q_mean, (p_mean - q_mean).abs()], dim=-1)
        logits = self.pair_head(pair_vec).squeeze(-1)
        return {
            "logits": logits,
            "affinity": torch.zeros_like(logits),
            "protein_sites": p_site,
            "peptide_sites": q_site,
            "window_weights": torch.ones((logits.shape[0], 1), device=logits.device, dtype=logits.dtype),
            "window_mask": torch.ones((logits.shape[0], 1), device=logits.device, dtype=torch.bool),
        }


class PepNNSeqBaseline(_BaseComparator):
    """PepNN-Seq reciprocal multi-head attention receptor binding-site predictor (Abdin et al., 2022)."""

    def __init__(self, input_dim: int = 1280, hidden_dim: int = 128, heads: int = 4, dropout: float = 0.15, layers: int = 2, **kw):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, **kw)
        self.task_capabilities = {"binary": False, "protein_site": True, "peptide_site": False}
        self.proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "q_self": nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True),
                        "q_norm1": nn.LayerNorm(hidden_dim),
                        "p_to_q": nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True),
                        "q_to_p": nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True),
                        "p_norm": nn.LayerNorm(hidden_dim),
                        "q_norm2": nn.LayerNorm(hidden_dim),
                        "p_ffn": nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 2, hidden_dim)),
                        "p_norm2": nn.LayerNorm(hidden_dim),
                    }
                )
                for _ in range(layers)
            ]
        )
        self.prot_site_head = nn.Linear(hidden_dim, 1)

    def forward(self, p=None, q=None, p_phys=None, q_phys=None, p_mask=None, q_mask=None, p_tokens=None, q_tokens=None, **kw):
        p_in, q_in = self._get_inputs(p, q, p_tokens, q_tokens, p_phys, q_phys, p_mask, q_mask)
        ph = self.proj(p_in)
        qh = self.proj(q_in)
        for blk in self.blocks:
            qs = blk["q_self"](qh, qh, qh, key_padding_mask=~q_mask, need_weights=False)[0]
            qh = blk["q_norm1"](qh + qs)
            pc = blk["p_to_q"](ph, qh, qh, key_padding_mask=~q_mask, need_weights=False)[0]
            qc = blk["q_to_p"](qh, ph, ph, key_padding_mask=~p_mask, need_weights=False)[0]
            ph = blk["p_norm"](ph + pc)
            qh = blk["q_norm2"](qh + qc)
            ph = blk["p_norm2"](ph + blk["p_ffn"](ph))
        p_site = self.prot_site_head(ph).squeeze(-1)
        # Untrained top-k summary logit to keep output schema uniform
        dummy_logits = masked_topk_mean(p_site, p_mask, k=8, dim=-1).squeeze(-1)
        return {
            "logits": dummy_logits,
            "affinity": torch.zeros_like(dummy_logits),
            "protein_sites": p_site,
            "peptide_sites": torch.zeros(q_mask.shape, device=p_site.device, dtype=p_site.dtype),
            "window_weights": torch.ones((dummy_logits.shape[0], 1), device=p_site.device, dtype=p_site.dtype),
            "window_mask": torch.ones((dummy_logits.shape[0], 1), device=p_site.device, dtype=torch.bool),
        }


class CAMPBaseline(_BaseComparator):
    """CAMP multi-scale CNN + peptide self-attention binary & peptide-site comparator (Lei et al., Nat. Commun. 2021)."""

    def __init__(self, input_dim: int = 1280, hidden_dim: int = 128, heads: int = 4, dropout: float = 0.15, **kw):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, **kw)
        self.task_capabilities = {"binary": True, "protein_site": False, "peptide_site": True}
        self.max_protein_len = 800
        self.p_proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.q_proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.p_convs = nn.ModuleList([nn.Conv1d(hidden_dim, hidden_dim, kernel_size=k, padding=k // 2) for k in (3, 5, 7)])
        self.q_convs = nn.ModuleList([nn.Conv1d(hidden_dim, hidden_dim, kernel_size=k, padding=k // 2) for k in (3, 5, 7)])
        self.p_ms_fuse = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.q_ms_fuse = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.q_self_attn = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.q_norm1 = nn.LayerNorm(hidden_dim)
        self.q_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.q_norm2 = nn.LayerNorm(hidden_dim)
        self.pep_site_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.pair_head = nn.Sequential(
            nn.Linear(hidden_dim * 8, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, p=None, q=None, p_phys=None, q_phys=None, p_mask=None, q_mask=None, p_tokens=None, q_tokens=None, **kw):
        p_in, q_in = self._get_inputs(p, q, p_tokens, q_tokens, p_phys, q_phys, p_mask, q_mask)
        pm = p_mask.unsqueeze(-1).to(p_in.dtype)
        qm = q_mask.unsqueeze(-1).to(q_in.dtype)
        ph0 = self.p_proj(p_in) * pm
        qh0 = self.q_proj(q_in) * qm
        p_ms = torch.cat([F.gelu(c(ph0.transpose(1, 2)).transpose(1, 2)) for c in self.p_convs], dim=-1)
        q_ms = torch.cat([F.gelu(c(qh0.transpose(1, 2)).transpose(1, 2)) for c in self.q_convs], dim=-1)
        ph = (ph0 + self.p_ms_fuse(p_ms)) * pm
        qh_cnn = (qh0 + self.q_ms_fuse(q_ms)) * qm
        qa = self.q_self_attn(qh_cnn, qh_cnn, qh_cnn, key_padding_mask=~q_mask, need_weights=False)[0]
        qh = self.q_norm1(qh_cnn + qa) * qm
        qh = self.q_norm2(qh + self.q_ffn(qh)) * qm
        p_mean = self._masked_mean(ph, p_mask)
        p_max = self._masked_max(ph, p_mask)
        q_mean = self._masked_mean(qh, q_mask)
        q_max = self._masked_max(qh, q_mask)
        p_pool = torch.cat([p_mean, p_max], dim=-1)
        q_pool = torch.cat([q_mean, q_max], dim=-1)
        p_exp = p_pool.unsqueeze(1).expand(-1, qh.shape[1], -1)
        q_site = self.pep_site_head(torch.cat([qh, p_exp], dim=-1)).squeeze(-1)
        logits = self.pair_head(
            torch.cat([p_pool, q_pool, p_pool * q_pool, (p_pool - q_pool).abs()], dim=-1)
        ).squeeze(-1)
        return {
            "logits": logits,
            "affinity": torch.zeros_like(logits),
            "protein_sites": torch.zeros(p_mask.shape, device=logits.device, dtype=logits.dtype),
            "peptide_sites": q_site,
            "window_weights": torch.ones((logits.shape[0], 1), device=logits.device, dtype=logits.dtype),
            "window_mask": torch.ones((logits.shape[0], 1), device=logits.device, dtype=torch.bool),
        }


def residue_supervised_contrastive_loss(
    proj: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 0.1,
    max_samples: int = 256,
) -> torch.Tensor:
    """Memory-safe supervised residue contrastive loss for PepBCL (Wang et al., 2022)."""
    mask = targets >= 0
    if not mask.any():
        return proj.new_zeros(())
    feats = F.normalize(proj[mask].float(), dim=-1)
    lbls = targets[mask].long()
    pos_idx = torch.nonzero(lbls == 1, as_tuple=False).squeeze(-1)
    neg_idx = torch.nonzero(lbls == 0, as_tuple=False).squeeze(-1)
    if pos_idx.numel() < 2 or neg_idx.numel() < 1:
        return proj.new_zeros(())
    # Balanced subsampling caps O(N^2) contrastive matrix at <=256 residues
    n_pos = min(pos_idx.numel(), max_samples // 2)
    n_neg = min(neg_idx.numel(), max_samples - n_pos)
    sel_pos = pos_idx[torch.randperm(pos_idx.numel(), device=proj.device)[:n_pos]]
    sel_neg = neg_idx[torch.randperm(neg_idx.numel(), device=proj.device)[:n_neg]]
    sel = torch.cat([sel_pos, sel_neg], dim=0)
    z = feats[sel]
    y = lbls[sel]
    sim = torch.matmul(z, z.T) / temperature
    eye = torch.eye(sim.shape[0], device=sim.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos_mask = (y.unsqueeze(0) == y.unsqueeze(1)) & (~eye)
    log_prob = sim - torch.logsumexp(sim, dim=-1, keepdim=True)
    pos_counts = pos_mask.sum(dim=-1)
    valid = pos_counts > 0
    if not valid.any():
        return proj.new_zeros(())
    mean_log_pos = (log_prob * pos_mask).sum(dim=-1)[valid] / pos_counts[valid].float()
    return (-mean_log_pos).mean().to(proj.dtype)


class PepBCLBaseline(_BaseComparator):
    """PepBCL partner-agnostic PLM + Conv/BiGRU + supervised residue contrastive head (Wang et al., Bioinformatics 2022)."""

    def __init__(self, input_dim: int = 1280, hidden_dim: int = 128, dropout: float = 0.15, **kw):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, **kw)
        self.task_capabilities = {"binary": False, "protein_site": True, "peptide_site": False}
        self.proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.conv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.bigru = nn.GRU(
            hidden_dim,
            hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.norm_gru = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.contrast_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 64))
        self.site_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, p=None, q=None, p_phys=None, q_phys=None, p_mask=None, q_mask=None, p_tokens=None, q_tokens=None, **kw):
        p_in, _ = self._get_inputs(p, q, p_tokens, q_tokens, p_phys, q_phys, p_mask, q_mask)
        pm = p_mask.unsqueeze(-1).to(p_in.dtype)
        ph = self.proj(p_in) * pm
        pt = ph.transpose(1, 2)
        local_ctx = 0.5 * (F.gelu(self.conv3(pt)) + F.gelu(self.conv5(pt))).transpose(1, 2)
        ph = self.norm1(ph + local_ctx) * pm
        lengths = p_mask.sum(dim=-1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(ph, lengths, batch_first=True, enforce_sorted=False)
        gru_out, _ = self.bigru(packed)
        gru_out, _ = nn.utils.rnn.pad_packed_sequence(gru_out, batch_first=True, total_length=ph.shape[1])
        ph = self.norm_gru(ph + gru_out.to(ph.dtype)) * pm
        ph = self.norm2(ph + self.ffn(ph)) * pm
        p_site = self.site_head(ph).squeeze(-1)
        c_proj = self.contrast_proj(ph)
        dummy_logits = masked_topk_mean(p_site, p_mask, k=8, dim=-1).squeeze(-1)
        return {
            "logits": dummy_logits,
            "affinity": torch.zeros_like(dummy_logits),
            "protein_sites": p_site,
            "peptide_sites": torch.zeros(q_mask.shape, device=p_site.device, dtype=p_site.dtype),
            "contrastive_embeddings": c_proj,
            "window_weights": torch.ones((dummy_logits.shape[0], 1), device=p_site.device, dtype=p_site.dtype),
            "window_mask": torch.ones((dummy_logits.shape[0], 1), device=p_site.device, dtype=torch.bool),
        }


class PepCABaseline(_BaseComparator):
    """PepCA partner-aware multi-input reciprocal co-attention receptor site predictor (Huang et al., iScience 2024)."""

    def __init__(self, input_dim: int = 1280, hidden_dim: int = 128, heads: int = 4, dropout: float = 0.15, layers: int = 2, **kw):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, **kw)
        self.task_capabilities = {"binary": False, "protein_site": True, "peptide_site": False}
        self.p_enc = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.q_enc = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.p_ms = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.q_ms = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.p_local_norm = nn.LayerNorm(hidden_dim)
        self.q_local_norm = nn.LayerNorm(hidden_dim)
        self.co_blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "p_from_q": nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True),
                        "q_from_p": nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True),
                        "p_norm1": nn.LayerNorm(hidden_dim),
                        "q_norm1": nn.LayerNorm(hidden_dim),
                        "p_ffn": nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim * 2),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(hidden_dim * 2, hidden_dim),
                        ),
                        "q_ffn": nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim * 2),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(hidden_dim * 2, hidden_dim),
                        ),
                        "p_norm2": nn.LayerNorm(hidden_dim),
                        "q_norm2": nn.LayerNorm(hidden_dim),
                    }
                )
                for _ in range(layers)
            ]
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, p=None, q=None, p_phys=None, q_phys=None, p_mask=None, q_mask=None, p_tokens=None, q_tokens=None, **kw):
        p_in, q_in = self._get_inputs(p, q, p_tokens, q_tokens, p_phys, q_phys, p_mask, q_mask)
        pm = p_mask.unsqueeze(-1).to(p_in.dtype)
        qm = q_mask.unsqueeze(-1).to(q_in.dtype)
        ph = self.p_enc(p_in) * pm
        qh = self.q_enc(q_in) * qm
        ph_local = self.p_local_norm(ph + F.gelu(self.p_ms(ph.transpose(1, 2)).transpose(1, 2))) * pm
        qh_cur = self.q_local_norm(qh + F.gelu(self.q_ms(qh.transpose(1, 2)).transpose(1, 2))) * qm
        ph_cur = ph_local
        for blk in self.co_blocks:
            pc = blk["p_from_q"](ph_cur, qh_cur, qh_cur, key_padding_mask=~q_mask, need_weights=False)[0]
            qc = blk["q_from_p"](qh_cur, ph_cur, ph_cur, key_padding_mask=~p_mask, need_weights=False)[0]
            ph_cur = blk["p_norm1"](ph_cur + pc) * pm
            qh_cur = blk["q_norm1"](qh_cur + qc) * qm
            ph_cur = blk["p_norm2"](ph_cur + blk["p_ffn"](ph_cur)) * pm
            qh_cur = blk["q_norm2"](qh_cur + blk["q_ffn"](qh_cur)) * qm
        p_site = self.decoder(torch.cat([ph_cur, ph_local], dim=-1)).squeeze(-1)
        dummy_logits = masked_topk_mean(p_site, p_mask, k=8, dim=-1).squeeze(-1)
        return {
            "logits": dummy_logits,
            "affinity": torch.zeros_like(dummy_logits),
            "protein_sites": p_site,
            "peptide_sites": torch.zeros(q_mask.shape, device=p_site.device, dtype=p_site.dtype),
            "window_weights": torch.ones((dummy_logits.shape[0], 1), device=p_site.device, dtype=p_site.dtype),
            "window_mask": torch.ones((dummy_logits.shape[0], 1), device=p_site.device, dtype=torch.bool),
        }


class TPepProBaseline(_BaseComparator):
    """TPepPro <=1,200-aa sequence TextCNN + Transformer binary classifier (Jin et al., Bioinformatics 2025)."""

    def __init__(self, input_dim: int = 1280, hidden_dim: int = 128, heads: int = 4, dropout: float = 0.15, **kw):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, **kw)
        self.task_capabilities = {"binary": True, "protein_site": False, "peptide_site": False}
        self.max_protein_len = 1200
        self.proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.text_cnn = nn.ModuleList([nn.Conv1d(hidden_dim, hidden_dim, kernel_size=k, padding=k // 2) for k in (3, 5, 7)])
        self.cnn_fuse = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.seg_proj = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 2, dropout=dropout, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim * 8, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _downsample_seq(self, h: torch.Tensor, mask: torch.Tensor, max_tokens: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        _, seq_len, _ = h.shape
        if seq_len <= max_tokens:
            return h, mask
        stride = math.ceil(seq_len / max_tokens)
        chunks_h, chunks_m = [], []
        for s in range(0, seq_len, stride):
            e = min(s + stride, seq_len)
            m = mask[:, s:e]
            seg_mean = self._masked_mean(h[:, s:e], m)
            seg_max = self._masked_max(h[:, s:e], m)
            chunks_h.append(self.seg_proj(torch.cat([seg_mean, seg_max], dim=-1)))
            chunks_m.append(m.any(dim=-1))
        return torch.stack(chunks_h, dim=1), torch.stack(chunks_m, dim=1)

    def forward(self, p=None, q=None, p_phys=None, q_phys=None, p_mask=None, q_mask=None, p_tokens=None, q_tokens=None, **kw):
        p_in, q_in = self._get_inputs(p, q, p_tokens, q_tokens, p_phys, q_phys, p_mask, q_mask)
        pm = p_mask.unsqueeze(-1).to(p_in.dtype)
        qm = q_mask.unsqueeze(-1).to(q_in.dtype)
        ph0 = self.proj(p_in) * pm
        qh0 = self.proj(q_in) * qm
        p_ms = torch.cat([F.gelu(c(ph0.transpose(1, 2)).transpose(1, 2)) for c in self.text_cnn], dim=-1)
        q_ms = torch.cat([F.gelu(c(qh0.transpose(1, 2)).transpose(1, 2)) for c in self.text_cnn], dim=-1)
        ph = (ph0 + self.cnn_fuse(p_ms)) * pm
        qh = (qh0 + self.cnn_fuse(q_ms)) * qm
        ph_ds, pm_ds = self._downsample_seq(ph, p_mask, max_tokens=64)
        joint = torch.cat([ph_ds, qh], dim=1)
        joint_mask = torch.cat([pm_ds, q_mask], dim=1)
        enc = self.transformer(joint, src_key_padding_mask=~joint_mask)
        p_enc = enc[:, : ph_ds.shape[1]]
        q_enc = enc[:, ph_ds.shape[1] :]
        p_out = torch.cat([self._masked_mean(p_enc, pm_ds), self._masked_max(p_enc, pm_ds)], dim=-1)
        q_out = torch.cat([self._masked_mean(q_enc, q_mask), self._masked_max(q_enc, q_mask)], dim=-1)
        logits = self.cls_head(
            torch.cat([p_out, q_out, p_out * q_out, (p_out - q_out).abs()], dim=-1)
        ).squeeze(-1)
        return {
            "logits": logits,
            "affinity": torch.zeros_like(logits),
            "protein_sites": torch.zeros(p_mask.shape, device=logits.device, dtype=logits.dtype),
            "peptide_sites": torch.zeros(q_mask.shape, device=logits.device, dtype=logits.dtype),
            "window_weights": torch.ones((logits.shape[0], 1), device=logits.device, dtype=logits.dtype),
            "window_mask": torch.ones((logits.shape[0], 1), device=logits.device, dtype=torch.bool),
        }


class PepBANBaseline(_BaseComparator):
    """PepBAN ESM-2 + 2-layer CNN + multi-glimpse low-rank Bilinear Attention Network (Li et al., JCIM 2025)."""

    def __init__(self, input_dim: int = 1280, hidden_dim: int = 128, glimpses: int = 2, dropout: float = 0.15, **kw):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, **kw)
        self.task_capabilities = {"binary": True, "protein_site": False, "peptide_site": False}
        self.glimpses = glimpses
        self.p_proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.q_proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.p_conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.p_conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.p_cnorm1 = nn.LayerNorm(hidden_dim)
        self.p_cnorm2 = nn.LayerNorm(hidden_dim)
        self.q_conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.q_conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.q_cnorm1 = nn.LayerNorm(hidden_dim)
        self.q_cnorm2 = nn.LayerNorm(hidden_dim)
        # Multi-glimpse low-rank BAN attention + bilinear value pooling projections
        self.att_u = nn.Linear(hidden_dim, hidden_dim * glimpses, bias=False)
        self.att_v = nn.Linear(hidden_dim, hidden_dim * glimpses, bias=False)
        self.val_u = nn.Linear(hidden_dim, hidden_dim * glimpses, bias=False)
        self.val_v = nn.Linear(hidden_dim, hidden_dim * glimpses, bias=False)
        self.ban_norm = nn.LayerNorm(hidden_dim)
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, p=None, q=None, p_phys=None, q_phys=None, p_mask=None, q_mask=None, p_tokens=None, q_tokens=None, **kw):
        p_in, q_in = self._get_inputs(p, q, p_tokens, q_tokens, p_phys, q_phys, p_mask, q_mask)
        pm = p_mask.unsqueeze(-1).to(p_in.dtype)
        qm = q_mask.unsqueeze(-1).to(q_in.dtype)
        ph = self.p_proj(p_in) * pm
        qh = self.q_proj(q_in) * qm
        ph = self.p_cnorm1(ph + F.gelu(self.p_conv1(ph.transpose(1, 2)).transpose(1, 2))) * pm
        ph = self.p_cnorm2(ph + F.gelu(self.p_conv2(ph.transpose(1, 2)).transpose(1, 2))) * pm
        qh = self.q_cnorm1(qh + F.gelu(self.q_conv1(qh.transpose(1, 2)).transpose(1, 2))) * qm
        qh = self.q_cnorm2(qh + F.gelu(self.q_conv2(qh.transpose(1, 2)).transpose(1, 2))) * qm

        bsz, lp, dim = ph.shape
        lq = qh.shape[1]
        au = F.relu(self.att_u(ph)).view(bsz, lp, self.glimpses, dim)
        av = F.relu(self.att_v(qh)).view(bsz, lq, self.glimpses, dim)
        att_logits = torch.einsum("bigd,bjgd->bgij", au, av) / math.sqrt(dim)
        pair_mask = (p_mask.unsqueeze(2) & q_mask.unsqueeze(1)).unsqueeze(1).expand(-1, self.glimpses, -1, -1)
        att = masked_softmax(att_logits.flatten(2), pair_mask.flatten(2), dim=-1).view(bsz, self.glimpses, lp, lq)

        # Bilinear interaction pooling without O(L_p * L_q * d) materialization
        vu = F.relu(self.val_u(ph)).view(bsz, lp, self.glimpses, dim)
        vv = F.relu(self.val_v(qh)).view(bsz, lq, self.glimpses, dim)
        v_att = torch.einsum("bgij,bjgd->bigd", att, vv)
        f_g = (vu * v_att).sum(dim=1)  # [B, G, d]
        ban_vec = self.ban_norm(f_g.sum(dim=1))

        p_mean = self._masked_mean(ph, p_mask)
        p_max = self._masked_max(ph, p_mask)
        q_mean = self._masked_mean(qh, q_mask)
        q_max = self._masked_max(qh, q_mask)
        logits = self.cls_head(torch.cat([ban_vec, p_mean, p_max, q_mean, q_max], dim=-1)).squeeze(-1)
        return {
            "logits": logits,
            "affinity": torch.zeros_like(logits),
            "protein_sites": torch.zeros(p_mask.shape, device=logits.device, dtype=logits.dtype),
            "peptide_sites": torch.zeros(q_mask.shape, device=logits.device, dtype=logits.dtype),
            "window_weights": torch.ones((logits.shape[0], 1), device=logits.device, dtype=logits.dtype),
            "window_mask": torch.ones((logits.shape[0], 1), device=logits.device, dtype=torch.bool),
        }


class IIDLPepPIBaseline(_BaseComparator):
    """IIDL-PepPI dual-view CNN + 2-layer bidirectional pragmatic attention joint comparator (Chen et al., IEEE TNNLS 2025)."""

    def __init__(self, input_dim: int = 1280, hidden_dim: int = 128, heads: int = 4, dropout: float = 0.15, layers: int = 2, **kw):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, **kw)
        self.task_capabilities = {"binary": True, "protein_site": True, "peptide_site": True}
        self.max_protein_len = 800
        self.p_proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.q_proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.p_local3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.p_local5 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.q_local3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.q_local5 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.p_lnorm = nn.LayerNorm(hidden_dim)
        self.q_lnorm = nn.LayerNorm(hidden_dim)
        self.pragmatic_blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "bi_pq": nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True),
                        "bi_qp": nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True),
                        "p_norm1": nn.LayerNorm(hidden_dim),
                        "q_norm1": nn.LayerNorm(hidden_dim),
                        "p_ffn": nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim * 2),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(hidden_dim * 2, hidden_dim),
                        ),
                        "q_ffn": nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim * 2),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(hidden_dim * 2, hidden_dim),
                        ),
                        "p_norm2": nn.LayerNorm(hidden_dim),
                        "q_norm2": nn.LayerNorm(hidden_dim),
                    }
                )
                for _ in range(layers)
            ]
        )
        self.p_gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.q_gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.p_site_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1)
        )
        self.q_site_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1)
        )
        self.pair_head = nn.Sequential(
            nn.Linear(hidden_dim * 8, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, p=None, q=None, p_phys=None, q_phys=None, p_mask=None, q_mask=None, p_tokens=None, q_tokens=None, **kw):
        p_in, q_in = self._get_inputs(p, q, p_tokens, q_tokens, p_phys, q_phys, p_mask, q_mask)
        pm = p_mask.unsqueeze(-1).to(p_in.dtype)
        qm = q_mask.unsqueeze(-1).to(q_in.dtype)
        ph = self.p_proj(p_in) * pm
        qh = self.q_proj(q_in) * qm
        pl = self.p_lnorm(
            ph + 0.5 * (F.gelu(self.p_local3(ph.transpose(1, 2))) + F.gelu(self.p_local5(ph.transpose(1, 2)))).transpose(1, 2)
        ) * pm
        ql = self.q_lnorm(
            qh + 0.5 * (F.gelu(self.q_local3(qh.transpose(1, 2))) + F.gelu(self.q_local5(qh.transpose(1, 2)))).transpose(1, 2)
        ) * qm
        pg, qg = ph, qh
        for blk in self.pragmatic_blocks:
            pc = blk["bi_pq"](pg, qg, qg, key_padding_mask=~q_mask, need_weights=False)[0]
            qc = blk["bi_qp"](qg, pg, pg, key_padding_mask=~p_mask, need_weights=False)[0]
            pg = blk["p_norm1"](pg + pc) * pm
            qg = blk["q_norm1"](qg + qc) * qm
            pg = blk["p_norm2"](pg + blk["p_ffn"](pg)) * pm
            qg = blk["q_norm2"](qg + blk["q_ffn"](qg)) * qm
        gp = self.p_gate(torch.cat([pl, pg], dim=-1))
        gq = self.q_gate(torch.cat([ql, qg], dim=-1))
        pf = (gp * pl + (1.0 - gp) * pg) * pm
        qf = (gq * ql + (1.0 - gq) * qg) * qm
        p_site = self.p_site_head(pf).squeeze(-1)
        q_site = self.q_site_head(qf).squeeze(-1)
        p_pool = torch.cat([self._masked_mean(pf, p_mask), self._masked_max(pf, p_mask)], dim=-1)
        q_pool = torch.cat([self._masked_mean(qf, q_mask), self._masked_max(qf, q_mask)], dim=-1)
        logits = self.pair_head(
            torch.cat([p_pool, q_pool, p_pool * q_pool, (p_pool - q_pool).abs()], dim=-1)
        ).squeeze(-1)
        return {
            "logits": logits,
            "affinity": torch.zeros_like(logits),
            "protein_sites": p_site,
            "peptide_sites": q_site,
            "window_weights": torch.ones((logits.shape[0], 1), device=logits.device, dtype=logits.dtype),
            "window_mask": torch.ones((logits.shape[0], 1), device=logits.device, dtype=torch.bool),
        }


class SPPIDERSeqBaseline(_BaseComparator):
    """SPPIDER-seq overlapping 1022/512 chunked 2-layer cross-attention site comparator (Porollo et al., Bioinformatics 2026)."""

    def __init__(self, input_dim: int = 1280, hidden_dim: int = 128, heads: int = 4, dropout: float = 0.15, layers: int = 2, **kw):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, **kw)
        self.task_capabilities = {"binary": False, "protein_site": True, "peptide_site": True}
        self.chunk_size = 1022
        self.chunk_stride = 512
        self.proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "p_to_q": nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True),
                        "q_to_p": nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True),
                        "p_norm1": nn.LayerNorm(hidden_dim),
                        "q_norm1": nn.LayerNorm(hidden_dim),
                        "p_ffn": nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim * 2),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(hidden_dim * 2, hidden_dim),
                        ),
                        "q_ffn": nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim * 2),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(hidden_dim * 2, hidden_dim),
                        ),
                        "p_norm2": nn.LayerNorm(hidden_dim),
                        "q_norm2": nn.LayerNorm(hidden_dim),
                    }
                )
                for _ in range(layers)
            ]
        )
        self.p_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1)
        )
        self.q_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, p=None, q=None, p_phys=None, q_phys=None, p_mask=None, q_mask=None, p_tokens=None, q_tokens=None, **kw):
        p_in, q_in = self._get_inputs(p, q, p_tokens, q_tokens, p_phys, q_phys, p_mask, q_mask)
        ph = self.proj(p_in)
        qh = self.proj(q_in)
        bsz, lp, _ = ph.shape
        total_p = torch.zeros((bsz, lp), device=ph.device, dtype=ph.dtype)
        counts_p = torch.zeros((bsz, lp), device=ph.device, dtype=ph.dtype)
        q_accum = torch.zeros_like(qh)
        q_count = torch.zeros((bsz, 1, 1), device=ph.device, dtype=ph.dtype)

        for start in range(0, lp, self.chunk_stride):
            end = min(start + self.chunk_size, lp)
            c_mask = p_mask[:, start:end]
            has_valid = c_mask.any(dim=-1)
            safe_cmask = c_mask.clone()
            if not torch.all(has_valid):
                safe_cmask[~has_valid, 0] = True
            p_cur = ph[:, start:end]
            q_cur = qh
            c_m = c_mask.unsqueeze(-1).to(ph.dtype)
            q_m = q_mask.unsqueeze(-1).to(ph.dtype)
            for blk in self.blocks:
                pc = blk["p_to_q"](p_cur, q_cur, q_cur, key_padding_mask=~q_mask, need_weights=False)[0]
                qc = blk["q_to_p"](q_cur, p_cur, p_cur, key_padding_mask=~safe_cmask, need_weights=False)[0]
                p_cur = blk["p_norm1"](p_cur + pc) * c_m
                q_cur = blk["q_norm1"](q_cur + qc) * q_m
                p_cur = blk["p_norm2"](p_cur + blk["p_ffn"](p_cur)) * c_m
                q_cur = blk["q_norm2"](q_cur + blk["q_ffn"](q_cur)) * q_m

            logits_chunk = self.p_head(p_cur).squeeze(-1) * c_mask.to(ph.dtype)
            total_p[:, start:end] = total_p[:, start:end] + logits_chunk
            counts_p[:, start:end] = counts_p[:, start:end] + c_mask.to(ph.dtype)
            q_accum = q_accum + q_cur * has_valid.to(ph.dtype).view(bsz, 1, 1)
            q_count = q_count + has_valid.to(ph.dtype).view(bsz, 1, 1)
            if end == lp:
                break

        p_site = total_p / counts_p.clamp(min=1.0)
        q_site = self.q_head(q_accum / q_count.clamp(min=1.0)).squeeze(-1)
        dummy_logits = masked_topk_mean(p_site, p_mask, k=8, dim=-1).squeeze(-1)
        return {
            "logits": dummy_logits,
            "affinity": torch.zeros_like(dummy_logits),
            "protein_sites": p_site,
            "peptide_sites": q_site,
            "window_weights": torch.ones((bsz, 1), device=p_site.device, dtype=p_site.dtype),
            "window_mask": torch.ones((bsz, 1), device=p_site.device, dtype=torch.bool),
        }


class GeoPepProxyBaseline(_BaseComparator):
    """Sequence-only KAN-inspired Fourier-basis proxy comparator (full GeoPep requires 3D ESM3 coordinates)."""

    def __init__(self, input_dim: int = 1280, hidden_dim: int = 128, dropout: float = 0.15, **kw):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, **kw)
        self.task_capabilities = {"binary": False, "protein_site": True, "peptide_site": False}
        self.proj = nn.Sequential(nn.Linear(input_dim + PHYSCHEM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.freq = nn.Linear(hidden_dim, hidden_dim)
        self.kan_out = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def forward(self, p=None, q=None, p_phys=None, q_phys=None, p_mask=None, q_mask=None, p_tokens=None, q_tokens=None, **kw):
        p_in, _ = self._get_inputs(p, q, p_tokens, q_tokens, p_phys, q_phys, p_mask, q_mask)
        pm = p_mask.unsqueeze(-1).to(p_in.dtype)
        ph = self.proj(p_in) * pm
        ang = self.freq(ph)
        kan_feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1) * pm
        p_site = self.kan_out(kan_feat).squeeze(-1)
        dummy_logits = masked_topk_mean(p_site, p_mask, k=8, dim=-1).squeeze(-1)
        return {
            "logits": dummy_logits,
            "affinity": torch.zeros_like(dummy_logits),
            "protein_sites": p_site,
            "peptide_sites": torch.zeros(q_mask.shape, device=p_site.device, dtype=p_site.dtype),
            "window_weights": torch.ones((dummy_logits.shape[0], 1), device=p_site.device, dtype=p_site.dtype),
            "window_mask": torch.ones((dummy_logits.shape[0], 1), device=p_site.device, dtype=torch.bool),
        }


# Losses and auxiliary gradient merging

def site_loss(logits: torch.Tensor, targets: torch.Tensor, positive_weight: float = 1.0) -> torch.Tensor:
    """Double-normalized masked residue BCE loss (per-complex mean, then batch mean)."""
    mask = targets >= 0
    raw = F.binary_cross_entropy_with_logits(
        logits.float(),
        targets.clamp(min=0).float(),
        reduction="none",
        pos_weight=logits.new_tensor(positive_weight, dtype=torch.float32),
    )
    count = mask.sum(-1)
    per_sample = (raw * mask).sum(-1) / count.clamp(min=1)
    annotated = count > 0
    return (per_sample * annotated).sum() / annotated.sum().clamp(min=1)


def classification_objective(
    output: dict,
    batch: dict,
    protein_weight: float = 0.1,
    peptide_weight: float = 0.1,
    protein_positive_weight: float = 1.0,
    peptide_positive_weight: float = 1.0,
    binary_weight: float = 1.0,
    contrastive_weight: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Joint multi-task objective supporting PepAnchor and task-specific SOTA baselines."""
    device = output["logits"].device
    total = output["logits"].new_zeros((), dtype=torch.float32)

    if binary_weight > 0.0:
        bce = F.binary_cross_entropy_with_logits(
            output["logits"].float(),
            batch["label"].to(device).float(),
        )
        total = total + binary_weight * bce
    else:
        bce = output["logits"].new_zeros((), dtype=torch.float32)

    if protein_weight > 0.0:
        protein = site_loss(output["protein_sites"], batch["p_sites"].to(device), protein_positive_weight)
        total = total + protein_weight * protein
    else:
        protein = output["logits"].new_zeros((), dtype=torch.float32)

    if peptide_weight > 0.0:
        peptide = site_loss(output["peptide_sites"], batch["q_sites"].to(device), peptide_positive_weight)
        total = total + peptide_weight * peptide
    else:
        peptide = output["logits"].new_zeros((), dtype=torch.float32)

    if contrastive_weight > 0.0 and "contrastive_embeddings" in output:
        cl = residue_supervised_contrastive_loss(output["contrastive_embeddings"], batch["p_sites"].to(device))
        total = total + contrastive_weight * cl
    else:
        cl = output["logits"].new_zeros((), dtype=torch.float32)

    return total, {
        "BCE": float(bce.detach().item()),
        "ProteinSiteLoss": float(protein.detach().item()),
        "PeptideSiteLoss": float(peptide.detach().item()),
        "ContrastiveLoss": float(cl.detach().item()),
    }


def merge_auxiliary_gradients(
    auxiliary_loss: torch.Tensor,
    model: nn.Module,
    weight: float = 0.05,
    mode: str = "aligned",
) -> Dict[str, float]:
    """Merge auxiliary affinity gradients via fixed, encoder-only, or cosine-gated routing."""
    if mode not in ("aligned", "fixed", "projected") or weight < 0:
        raise ValueError("Invalid auxiliary gradient mode/weight")
    shared = model.shared_parameters()
    private = [p for p in model.affinity_head.parameters() if p.requires_grad]
    gradients = torch.autograd.grad(auxiliary_loss, shared + private, allow_unused=True)
    aligned = [(p, g) for p, g in zip(shared, gradients[: len(shared)]) if p.grad is not None and g is not None]
    if aligned:
        dot = sum((p.grad.detach() * g.detach()).sum() for p, g in aligned)
        main_norm = sum(p.grad.detach().square().sum() for p, _ in aligned).sqrt()
        aux_norm = sum(g.detach().square().sum() for _, g in aligned).sqrt()
        cosine = float((dot / (main_norm * aux_norm).clamp(min=1e-12)).detach().item())
    else:
        cosine = 0.0
    gate = max(0.0, min(1.0, cosine)) if mode == "aligned" else 1.0
    projection = (
        float((dot / main_norm.square().clamp(min=1e-12)).detach().item())
        if aligned and mode == "projected" and cosine < 0
        else 0.0
    )
    for parameter, gradient in zip(shared, gradients[: len(shared)]):
        if gradient is not None:
            if parameter.grad is None:
                if mode in ("fixed", "projected"):
                    parameter.grad = gradient.detach().clone() * weight
            else:
                addition = gradient.detach()
                if projection:
                    addition = addition - projection * parameter.grad.detach()
                parameter.grad.add_(addition, alpha=weight * gate)
    for parameter, gradient in zip(private, gradients[len(shared) :]):
        if gradient is not None:
            parameter.grad = gradient.detach().clone() * weight
    return {"AuxCosine": cosine, "AuxGate": gate, "AuxLoss": float(auxiliary_loss.detach().item())}


# Model factory and batch helper

NEURAL_MODEL_REGISTRY = {
    "pepanchor": PepAnchor,
    "umppi_baseline": UMPPIBaseline,
    "pepnn_seq": PepNNSeqBaseline,
    "camp": CAMPBaseline,
    "pepbcl": PepBCLBaseline,
    "pepca": PepCABaseline,
    "tpeppro": TPepProBaseline,
    "pepban": PepBANBaseline,
    "iidl_peppi": IIDLPepPIBaseline,
    "sppider_seq": SPPIDERSeqBaseline,
    "geopep_proxy": GeoPepProxyBaseline,
}

MODEL_NAME_ALIASES = {
    "fullpepmil": "pepanchor",
    "pepanchor": "pepanchor",
}


def canonical_model_name(name: str) -> str:
    key = str(name).strip().lower()
    return MODEL_NAME_ALIASES.get(key, key)


SHALLOW_MODEL_NAMES = (
    "frozen_esm2_extratrees",
    "frozen_esm2_l2_logreg",
    "entity_frequency_shortcut",
)

# Comparator metadata and task scopes
SOTA_PAPER_PROVENANCE: Dict[str, dict] = {
    "pepanchor": {
        "display_name": "PepAnchor (Ours)",
        "citation": "Proposed Framework",
        "year": 2026,
        "venue": "Proposed",
        "official_repo": "N/A (Proposed)",
        "tasks": "B+P+L",
        "length_cap": "Full (4,911)",
        "protocol_note": "Frozen ESM-2 510/384 overlap + 8D physchem + 4-head reciprocal cross-attention + site-logit MIL readout.",
    },
    "umppi_baseline": {
        "display_name": "UMPPI",
        "citation": "Xiong et al. (2025)",
        "year": 2025,
        "venue": "J. Chem. Inf. Model.",
        "official_repo": "https://github.com/CSUBioGroup/UMPPI",
        "tasks": "B+P+L",
        "length_cap": "<=679",
        "protocol_note": "Unified ESM-2 multi-branch dual-chain attention comparator with 679-aa receptor prefix cap and 1:1:1 multi-task weights.",
    },
    "pepnn_seq": {
        "display_name": "PepNN-Seq",
        "citation": "Abdin et al. (2022)",
        "year": 2022,
        "venue": "Commun. Biol.",
        "official_repo": "https://gitlab.com/oabdin/pepnn",
        "tasks": "P",
        "length_cap": "Full",
        "protocol_note": "Reciprocal multi-head attention receptor binding-site predictor (re-implemented on shared frozen ESM-2 cache).",
    },
    "camp": {
        "display_name": "CAMP",
        "citation": "Lei et al. (2021)",
        "year": 2021,
        "venue": "Nat. Commun.",
        "official_repo": "https://github.com/twopin/CAMP",
        "tasks": "B+L",
        "length_cap": "<=800",
        "protocol_note": "Multi-scale 1D-CNN (k=3,5,7) + peptide self-attention + [mean,max] dense readout for binary PepPI and peptide sites on shared ESM-2 splits.",
    },
    "pepbcl": {
        "display_name": "PepBCL",
        "citation": "Wang et al. (2022)",
        "year": 2022,
        "venue": "Bioinformatics",
        "official_repo": "https://github.com/Ruheng-W/PepBCL",
        "tasks": "P",
        "length_cap": "Full",
        "protocol_note": "Partner-agnostic receptor sequence Conv/BiGRU + 64-d supervised residue contrastive learning head on shared ESM-2 splits.",
    },
    "pepca": {
        "display_name": "PepCA",
        "citation": "Huang et al. (2024)",
        "year": 2024,
        "venue": "iScience",
        "official_repo": "https://github.com/cloudaner115/PepCA",
        "tasks": "P",
        "length_cap": "Full",
        "protocol_note": "Partner-aware multi-input 2-layer reciprocal co-attention encoder-decoder for full-length receptor binding sites on shared ESM-2 splits.",
    },
    "tpeppro": {
        "display_name": "TPepPro",
        "citation": "Jin et al. (2025)",
        "year": 2025,
        "venue": "Bioinformatics",
        "official_repo": "https://github.com/wanglabhku/TPepPro",
        "tasks": "B",
        "length_cap": "<=1,200",
        "protocol_note": "Sequence-only <=1,200-aa TextCNN (k=3,5,7) + 2-layer Transformer Encoder binary classifier on shared ESM-2 splits.",
    },
    "pepban": {
        "display_name": "PepBAN",
        "citation": "Li et al. (2025)",
        "year": 2025,
        "venue": "J. Chem. Inf. Model.",
        "official_repo": "https://github.com/SyLi22/PepBAN",
        "tasks": "B",
        "length_cap": "Full",
        "protocol_note": "2-layer 1D-CNN + 2-glimpse low-rank Bilinear Attention Network (BAN) binary interaction classifier on shared ESM-2 splits.",
    },
    "iidl_peppi": {
        "display_name": "IIDL-PepPI",
        "citation": "Chen et al. (2025)",
        "year": 2025,
        "venue": "IEEE Trans. Neural Netw. Learn. Syst.",
        "official_repo": "https://github.com/ShutaoChen97/IIDL-PepPI",
        "tasks": "B+P+L",
        "length_cap": "<=800 (Fixed)",
        "protocol_note": "Dual-view multi-scale CNN + 2-layer bidirectional pragmatic attention with gated fusion for joint binary + dual-chain site prediction (single-sequence ESM-2 adaptation).",
    },
    "sppider_seq": {
        "display_name": "SPPIDER-seq",
        "citation": "Porollo et al. (2026)",
        "year": 2026,
        "venue": "Bioinformatics",
        "official_repo": "https://github.com/aporollo-lab/SPPIDER-seq",
        "tasks": "P+L",
        "length_cap": "Chunked 1022/512",
        "protocol_note": "Overlapping 1,022/512 chunked 2-layer partner-aware cross-attention dual-chain binding-site predictor on shared ESM-2 splits.",
    },
    "frozen_esm2_extratrees": {
        "display_name": "Frozen ESM-2 + ExtraTrees",
        "citation": "Fernandez-Diaz et al. (2024)",
        "year": 2024,
        "venue": "Bioinformatics",
        "official_repo": "N/A (scikit-learn)",
        "tasks": "B",
        "length_cap": "Full (mean)",
        "protocol_note": "Mean-pooled frozen ESM-2 + 8D physchem pair summary with 300-tree ExtraTrees classifier.",
    },
    "frozen_esm2_l2_logreg": {
        "display_name": "Frozen ESM-2 + L2 LogReg",
        "citation": "Bernett et al. (2024)",
        "year": 2024,
        "venue": "Brief. Bioinform.",
        "official_repo": "N/A (scikit-learn)",
        "tasks": "B",
        "length_cap": "Full (mean)",
        "protocol_note": "Mean-pooled frozen ESM-2 + 8D physchem pair summary with L2-regularized logistic regression.",
    },
    "entity_frequency_shortcut": {
        "display_name": "Entity-Frequency Shortcut",
        "citation": "Bernett et al. (2024)",
        "year": 2024,
        "venue": "Brief. Bioinform.",
        "official_repo": "N/A (Diagnostic)",
        "tasks": "B (Audit)",
        "length_cap": "N/A",
        "protocol_note": "Sequence-blind receptor positive-rate inversion leakage diagnostic.",
    },
}


def resolve_ablation_config(ablation: str = "full_model", overrides: Optional[dict] = None) -> dict:
    if ablation not in ABLATION_PRESETS:
        raise KeyError(f"Unknown ablation '{ablation}'. Available: {sorted(ABLATION_PRESETS.keys())}")
    cfg = dict(ABLATION_PRESETS["full_model"])
    cfg.update(ABLATION_PRESETS[ablation])
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v
    cfg["site_head"] = SITE_HEAD_ALIASES.get(cfg.get("site_head", "linear_baseline"), cfg.get("site_head", "linear_baseline"))
    cfg["matching_residual"] = MATCHING_ARM_ALIASES.get(
        cfg.get("matching_residual", "baseline"), cfg.get("matching_residual", "baseline")
    )
    return cfg


def build_model(
    model_name: str = "pepanchor",
    ablation: str = "full_model",
    input_dim: int = 1280,
    hidden_dim: int = 128,
    heads: int = 4,
    dropout: float = 0.15,
    use_esm_cache: bool = True,
    token_embed_dim: int = 64,
    seed: int = 42,
    overrides: Optional[dict] = None,
) -> Tuple[nn.Module, dict]:
    """Instantiate PepAnchor (with ablation/control flags) or any runnable SOTA comparator."""
    key = canonical_model_name(model_name)
    if key not in NEURAL_MODEL_REGISTRY:
        raise KeyError(f"Unknown neural model '{model_name}'. Available: {sorted(NEURAL_MODEL_REGISTRY.keys())}")

    cfg = resolve_ablation_config(ablation=ablation, overrides=overrides)
    if key == "pepanchor":
        model = PepAnchor(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            heads=heads,
            dropout=dropout,
            attention=bool(cfg["attention"]),
            site_pool=bool(cfg["site_pool"]),
            physicochemical=bool(cfg["physicochemical"]),
            window_size=int(cfg.get("window_size", 256)),
            window_stride=int(cfg.get("window_stride", 192)),
            window_readout=str(cfg["window_readout"]),
            site_head=str(cfg["site_head"]),
            site_head_seed=int(seed),
            matching_residual=str(cfg["matching_residual"]),
            matching_seed=int(seed),
            auxiliary_enabled=float(cfg.get("auxiliary_weight", 0.0)) > 0.0,
            netsurfp3_adapter=bool(cfg.get("netsurfp3_adapter", False)),
            use_esm_cache=use_esm_cache,
            token_embed_dim=token_embed_dim,
        )
        cfg["max_protein_len"] = 510 if not cfg["full_protein"] else None
        cfg["binary_weight"] = 1.0
        cfg["contrastive_weight"] = 0.0
        return model, cfg

    cls = NEURAL_MODEL_REGISTRY[key]
    kwargs = dict(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        use_esm_cache=use_esm_cache,
        token_embed_dim=token_embed_dim,
    )
    if key in ("umppi_baseline", "pepnn_seq", "camp", "pepca", "tpeppro", "iidl_peppi", "sppider_seq"):
        kwargs["heads"] = heads
    if key in ("umppi_baseline", "pepnn_seq", "camp", "pepbcl", "pepca", "tpeppro", "pepban", "iidl_peppi", "sppider_seq", "geopep_proxy"):
        kwargs["dropout"] = dropout

    model = cls(**kwargs)
    caps = model.task_capabilities
    cfg["full_protein"] = True
    cfg["max_protein_len"] = model.max_protein_len
    cfg["auxiliary_weight"] = 0.0
    cfg["binary_weight"] = 1.0 if caps["binary"] else 0.0
    if key == "umppi_baseline":
        cfg["protein_site_weight"] = 1.0
        cfg["peptide_site_weight"] = 1.0
    elif caps["binary"]:
        cfg["protein_site_weight"] = 0.1 if caps["protein_site"] else 0.0
        cfg["peptide_site_weight"] = 0.1 if caps["peptide_site"] else 0.0
    else:
        cfg["protein_site_weight"] = 1.0 if caps["protein_site"] else 0.0
        cfg["peptide_site_weight"] = 1.0 if caps["peptide_site"] else 0.0
    cfg["contrastive_weight"] = 0.1 if key == "pepbcl" else 0.0
    return model, cfg


def model_inputs(batch: dict, device: torch.device) -> dict:
    """Move available sequence/feature tensors from collated batch onto target device."""
    keys = ("p", "q", "p_tokens", "q_tokens", "p_phys", "q_phys", "p_mask", "q_mask", "p_struct")
    return {k: batch[k].to(device, non_blocking=True) for k in keys if k in batch and isinstance(batch[k], torch.Tensor)}


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (trainable_params, total_params)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return int(trainable), int(total)
