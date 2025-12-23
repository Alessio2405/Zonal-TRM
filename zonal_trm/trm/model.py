from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TRMConfig:
    vocab_size: int = 64
    seq_len: int = 32
    d_model: int = 256
    n_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.1

    # TRM recursion
    n_inner: int = 4         # z updates per supervision step
    T_outer: int = 4         # improvement passes per supervision step
    N_sup: int = 8           # supervision steps (detach between)

    # q head / correctness predictor
    q_pool: str = "mean"     # "mean" or "cls"

    # zonal (regions)
    regions: int = 1
    coverage: Optional[List[float]] = None   # per-region float in (0,1]
    drop: Optional[List[float]] = None       # per-region update-drop prob
    n_inner_per_region: Optional[List[int]] = None
    T_outer_per_region: Optional[List[int]] = None  # optional

    # chairman router
    use_router: bool = False
    router_hidden: int = 128
    entropy_reg: float = 0.0
    z_div_reg: float = 0.0


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.ln1(x)
        h, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + h
        x = x + self.mlp(self.ln2(x))
        return x


class TRMCell(nn.Module):
    # Shared update network f_theta. Produces:
    # - dz: delta for z
    # - dy: delta logits for y
    # - q_logit: correctness confidence for current region
    def __init__(self, cfg: TRMConfig):
        super().__init__()
        self.cfg = cfg
        V, D, L = cfg.vocab_size, cfg.d_model, cfg.seq_len

        self.x_emb = nn.Embedding(V, D)
        self.y_to_emb = nn.Linear(V, D, bias=False)
        self.pos = nn.Parameter(torch.randn(1, L, D) * 0.02)

        self.in_proj = nn.Linear(D * 3, D)
        self.blocks = nn.ModuleList([TransformerBlock(D, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers)])
        self.out_ln = nn.LayerNorm(D)

        self.z_head = nn.Linear(D, D)   # dz
        self.y_head = nn.Linear(D, V)   # dy logits delta
        self.q_head = nn.Linear(D, 1)   # confidence

    def forward(self, x_tokens: torch.Tensor, y_logits: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_tokens: [B, L]
        # y_logits: [B, L, V]
        # z:        [B, L, D]
        B, L = x_tokens.shape

        x = self.x_emb(x_tokens) + self.pos[:, :L, :]
        y_prob = F.softmax(y_logits, dim=-1)
        y = self.y_to_emb(y_prob)

        h = torch.cat([x, y, z], dim=-1)
        h = self.in_proj(h)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_ln(h)

        dz = self.z_head(h)
        dy = self.y_head(h)

        pooled = h[:, 0, :] if self.cfg.q_pool == "cls" else h.mean(dim=1)
        q_logit = self.q_head(pooled)  # [B,1]

        return dz, dy, q_logit


class TRMCore(nn.Module):
    # Baseline TRM.
    def __init__(self, cfg: TRMConfig):
        super().__init__()
        self.cfg = cfg
        self.cell = TRMCell(cfg)

        self.z0 = nn.Parameter(torch.zeros(1, cfg.seq_len, cfg.d_model))
        self.y0 = nn.Parameter(torch.zeros(1, cfg.seq_len, cfg.vocab_size))

    def init_state(self, batch_size: int, device: torch.device):
        z = self.z0.expand(batch_size, -1, -1).contiguous().to(device)
        y = self.y0.expand(batch_size, -1, -1).contiguous().to(device)
        return y, z

    @torch.no_grad()
    def _outer_pass_no_grad(self, x_tokens, y, z, n_inner: int, coverage: float, drop: float):
        for _ in range(n_inner):
            dz, _, _ = self.cell(x_tokens, y, z)
            keep = (torch.rand((y.shape[0], 1, 1), device=y.device) > drop).float() if drop > 0 else 1.0
            z = z + keep * dz
        _, dy, q = self.cell(x_tokens, y, z)
        keep = (torch.rand((y.shape[0], 1, 1), device=y.device) > drop).float() if drop > 0 else 1.0
        m = (torch.rand((y.shape[0], y.shape[1], 1), device=y.device) < coverage).float() if coverage < 1.0 else 1.0
        y = y + keep * m * dy
        return y, z, q

    def _outer_pass_with_grad(self, x_tokens, y, z, n_inner: int, coverage: float, drop: float):
        for _ in range(n_inner):
            dz, _, _ = self.cell(x_tokens, y, z)
            keep = (torch.rand((y.shape[0], 1, 1), device=y.device) > drop).float() if drop > 0 else 1.0
            z = z + keep * dz
        _, dy, q = self.cell(x_tokens, y, z)
        keep = (torch.rand((y.shape[0], 1, 1), device=y.device) > drop).float() if drop > 0 else 1.0
        m = (torch.rand((y.shape[0], y.shape[1], 1), device=y.device) < coverage).float() if coverage < 1.0 else 1.0
        y = y + keep * m * dy
        return y, z, q

    def deep_recursion(self, x_tokens, y, z, n_inner: int, T_outer: int, coverage: float = 1.0, drop: float = 0.0):
        for _ in range(max(T_outer - 1, 0)):
            y, z, _ = self._outer_pass_no_grad(x_tokens, y, z, n_inner=n_inner, coverage=coverage, drop=drop)
        y, z, q = self._outer_pass_with_grad(x_tokens, y, z, n_inner=n_inner, coverage=coverage, drop=drop)
        return y, z, q

    def forward(self, x_tokens: torch.Tensor, target_tokens: Optional[torch.Tensor] = None,
                loss_on_all_steps: bool = False) -> dict:
        B, L = x_tokens.shape
        device = x_tokens.device
        y, z = self.init_state(B, device)

        losses = []
        q_logits = []

        for _ in range(self.cfg.N_sup):
            y, z, q = self.deep_recursion(
                x_tokens, y, z,
                n_inner=self.cfg.n_inner,
                T_outer=self.cfg.T_outer,
                coverage=1.0,
                drop=0.0,
            )
            q_logits.append(q)

            if target_tokens is not None and loss_on_all_steps:
                losses.append(F.cross_entropy(y.reshape(-1, y.shape[-1]), target_tokens.reshape(-1)))

            y = y.detach()
            z = z.detach()

        out = {"y_logits": y, "q_logit": q_logits[-1]}
        if target_tokens is not None:
            final_loss = F.cross_entropy(y.reshape(-1, y.shape[-1]), target_tokens.reshape(-1))
            out["loss_y"] = (sum(losses) / len(losses)) if (losses and loss_on_all_steps) else final_loss
        return out


class ZonalTRM(nn.Module):
    # Parallel regions + hard select by q (inference) + optional router.
    def __init__(self, cfg: TRMConfig):
        super().__init__()
        assert cfg.regions >= 1
        self.cfg = cfg
        self.cell = TRMCell(cfg)

        self.z0 = nn.Parameter(torch.zeros(1, cfg.seq_len, cfg.d_model))
        self.y0 = nn.Parameter(torch.zeros(1, cfg.seq_len, cfg.vocab_size))

        R = cfg.regions
        self.coverage = cfg.coverage or [1.0] * R
        self.drop = cfg.drop or [0.0] * R
        self.n_inner = cfg.n_inner_per_region or [cfg.n_inner] * R
        self.T_outer = cfg.T_outer_per_region or [cfg.T_outer] * R

        assert len(self.coverage) == R
        assert len(self.drop) == R
        assert len(self.n_inner) == R
        assert len(self.T_outer) == R

        self.use_router = cfg.use_router
        if self.use_router:
            D = cfg.d_model
            self.router = nn.Sequential(
                nn.Linear(D, cfg.router_hidden),
                nn.GELU(),
                nn.Linear(cfg.router_hidden, 1),
            )

    def init_state(self, batch_size: int, device: torch.device):
        R = self.cfg.regions
        z = self.z0.expand(batch_size, -1, -1).contiguous().to(device)
        y = self.y0.expand(batch_size, -1, -1).contiguous().to(device)
        z = z.unsqueeze(1).expand(-1, R, -1, -1).contiguous()
        y = y.unsqueeze(1).expand(-1, R, -1, -1).contiguous()
        return y, z

    @staticmethod
    def _region_repeat(param_list: List[float], B: int, device: torch.device, dtype=torch.float32):
        t = torch.tensor(param_list, device=device, dtype=dtype)  # [R]
        return t.unsqueeze(0).expand(B, -1).contiguous()          # [B,R]

    def _outer_pass(self, x_tokens, y, z, n_inner_max: int, coverage, drop, active_inner_mask: torch.Tensor, active_outer_mask: torch.Tensor):
        B, R, L, V = y.shape
        D = z.shape[-1]
        BR = B * R
        x_f = x_tokens.reshape(BR, L)
        y_f = y.reshape(BR, L, V)
        z_f = z.reshape(BR, L, D)

        cov_f = coverage.reshape(BR, 1, 1)
        drop_f = drop.reshape(BR, 1, 1)

        for inner_i in range(n_inner_max):
            act_inner = active_inner_mask[:, :, inner_i].reshape(BR, 1, 1)
            dz, _, _ = self.cell(x_f, y_f, z_f)
            keep = (torch.rand_like(drop_f) > drop_f).float() if torch.any(drop_f > 0) else 1.0
            z_f = z_f + act_inner * keep * dz

        _, dy, q = self.cell(x_f, y_f, z_f)
        keep = (torch.rand_like(drop_f) > drop_f).float() if torch.any(drop_f > 0) else 1.0
        m = (torch.rand((BR, L, 1), device=y_f.device) < cov_f).float() if torch.any(cov_f < 1.0) else 1.0

        act_outer = active_outer_mask.reshape(BR, 1, 1)
        y_f = y_f + act_outer * keep * m * dy

        y = y_f.reshape(B, R, L, V)
        z = z_f.reshape(B, R, L, D)
        q = q.reshape(B, R, 1)
        return y, z, q

    def deep_recursion(self, x_tokens, y, z, n_inner_list: List[int], T_outer_list: List[int], coverage_list: List[float], drop_list: List[float]):
        B, R, L = x_tokens.shape
        device = x_tokens.device

        n_inner_max = max(n_inner_list)
        T_outer_max = max(T_outer_list)

        coverage = self._region_repeat(coverage_list, B, device).to(y.dtype)   # [B,R]
        drop = self._region_repeat(drop_list, B, device).to(y.dtype)           # [B,R]

        n_inner_t = torch.tensor(n_inner_list, device=device).unsqueeze(0).expand(B, -1)  # [B,R]
        inner_steps = torch.arange(n_inner_max, device=device).view(1, 1, -1).expand(B, R, -1)
        active_inner_mask = (inner_steps < n_inner_t.unsqueeze(-1)).float()

        T_outer_t = torch.tensor(T_outer_list, device=device).unsqueeze(0).expand(B, -1)  # [B,R]

        q_last = None
        for outer_i in range(max(T_outer_max - 1, 0)):
            with torch.no_grad():
                act_outer = (outer_i < T_outer_t).float()
                y, z, q_last = self._outer_pass(x_tokens, y, z, n_inner_max, coverage, drop, active_inner_mask, act_outer)

        # final grad pass: every region that has at least 1 outer pass updates once
        act_outer = (T_outer_t > 0).float()
        y, z, q_last = self._outer_pass(x_tokens, y, z, n_inner_max, coverage, drop, active_inner_mask, act_outer)
        return y, z, q_last

    def _correctness(self, y_logits: torch.Tensor, target_tokens: torch.Tensor) -> torch.Tensor:
        pred = y_logits.argmax(dim=-1)  # [B,R,L]
        target = target_tokens.unsqueeze(1).expand_as(pred)
        return (pred == target).all(dim=-1).float()  # [B,R]

    def _router_weights(self, z: torch.Tensor) -> torch.Tensor:
        pooled = z.mean(dim=2)  # [B,R,D]
        logits = self.router(pooled).squeeze(-1)
        return F.softmax(logits, dim=-1)

    def forward(self, x_tokens: torch.Tensor, target_tokens: Optional[torch.Tensor] = None,
                inference: bool = False) -> dict:
        B, L = x_tokens.shape
        R = self.cfg.regions
        device = x_tokens.device

        xR = x_tokens.unsqueeze(1).expand(-1, R, -1).contiguous()
        y, z = self.init_state(B, device)

        q_logits_steps = []
        for _ in range(self.cfg.N_sup):
            y, z, q = self.deep_recursion(
                xR, y, z,
                n_inner_list=self.n_inner,
                T_outer_list=self.T_outer,
                coverage_list=self.coverage,
                drop_list=self.drop,
            )
            q_logits_steps.append(q)
            y = y.detach()
            z = z.detach()

        q_final = q_logits_steps[-1].squeeze(-1)   # [B,R]

        if inference:
            if self.use_router:
                w = self._router_weights(z)  # [B,R]
                y_merged = torch.einsum("br,brlv->blv", w, y)
                return {"y_logits": y_merged, "router_w": w, "q_logit": q_final}
            idx = q_final.argmax(dim=-1)
            y_sel = y[torch.arange(B, device=device), idx, :, :]
            return {"y_logits": y_sel, "q_logit": q_final, "selected_region": idx}

        out = {"y_logits_regions": y, "q_logit": q_final}

        if target_tokens is not None:
            # loss over all regions
            y_loss = 0.0
            for r in range(R):
                y_loss = y_loss + F.cross_entropy(y[:, r].reshape(-1, y.shape[-1]), target_tokens.reshape(-1))
            y_loss = y_loss / R

            correct = self._correctness(y, target_tokens)
            q_loss = F.binary_cross_entropy_with_logits(q_final, correct)

            total = y_loss + q_loss

            if self.use_router and (self.cfg.entropy_reg > 0 or self.cfg.z_div_reg > 0):
                w = self._router_weights(z)
                if self.cfg.entropy_reg > 0:
                    entropy = -(w * (w.clamp_min(1e-9)).log()).sum(dim=-1).mean()
                    total = total - self.cfg.entropy_reg * entropy
                    out["reg_entropy"] = entropy

                if self.cfg.z_div_reg > 0 and R > 1:
                    pooled = F.normalize(z.mean(dim=2), dim=-1)  # [B,R,D]
                    sim = torch.einsum("brd,bsd->brs", pooled, pooled)  # [B,R,R]
                    off = sim - torch.eye(R, device=device).unsqueeze(0)
                    denom = R * (R - 1)
                    sim_mean = off.sum(dim=(1, 2)) / denom
                    div = 1.0 - sim_mean.mean()
                    total = total + self.cfg.z_div_reg * (1.0 - div)
                    out["reg_z_div"] = div

            out["loss_y"] = y_loss
            out["loss_q"] = q_loss
            out["loss_total"] = total

        return out
