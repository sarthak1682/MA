"""Factored Sparse-Attention and State-Switched MoE World-Model Predictors.

Implements three matched-architecture variants for Go/No-Go and Multi-Task JEPA:
  - baseline:  Monolithic K=1 causal AdaLN Transformer with dense FFN.
  - variant_a: Factored K-slot AdaLN Transformer with entity-level sparse
                   cross-attention gates (self-history g_{k<-k} == 1 unimpeded;
                   current-step cross-entity gate g_{k<-j}^{(t)} broadcast across history).
  - variant_b: Variant A + relative coordinates & radial contact geometry in gate &
                   relational contact value MLP + State-Switched MoE FFN (R=4 experts with
                   expert_mlp_dim = mlp_dim // R for matched parameter budget).
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

VariantType = Literal["baseline", "variant_a", "variant_b"]
ActionSlotMode = Literal["broadcast", "slot0", "learned"]


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class FactoredSparseAttention(nn.Module):
    """Multi-head causal self-attention over (T, K) factored slot tokens with entity-level gating."""

    def __init__(
        self,
        dim: int,
        heads: int = 16,
        dim_head: int = 64,
        dropout: float = 0.0,
        variant: VariantType = "baseline",
        pos_dim: int = 2,
        gate_init_bias: float = 1.0,
        contact_radius: float = 50.0 / 256.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.inner_dim = heads * dim_head
        self.scale = dim_head**-0.5
        self.variant = variant
        self.pos_dim = pos_dim
        self.contact_radius = float(contact_radius)

        self.to_qkv = nn.Linear(dim, 3 * self.inner_dim, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(self.inner_dim, dim, bias=False),
            nn.Dropout(dropout),
        )
        self.attn_dropout = nn.Dropout(dropout)

        if variant in ("variant_a", "variant_b"):
            gate_in_dim = 2 * dim + (pos_dim if variant == "variant_b" else 0)
            self.gate_mlp = nn.Sequential(
                nn.Linear(gate_in_dim, dim),
                nn.GELU(),
                nn.Linear(dim, 1),
            )
            # Open gates moderately at init so gradients flow cleanly before sparsity pruning
            nn.init.constant_(self.gate_mlp[-1].bias, gate_init_bias)
        else:
            self.gate_mlp = None

        if variant == "variant_b":
            geom_dim = pos_dim + 2
            self.dist_gate_mlp = nn.Sequential(
                nn.Linear(geom_dim, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.dist_gate_mlp[-1].bias)
            # Nonlinear relative contact MLP injected strictly in proportion to cross-entity attention
            self.rel_pos_v = nn.Sequential(
                nn.Linear(geom_dim, dim),
                nn.GELU(),
                nn.Linear(dim, self.inner_dim, bias=False),
            )
        else:
            self.dist_gate_mlp = None
            self.rel_pos_v = None

    def _compute_pair_geometry(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (rel, geom_feat) where geom_feat = [rel_x, rel_y, dist, margin] of shape (B, T, K, K, pos_dim+2)."""
        rel = pos.unsqueeze(3) - pos.unsqueeze(2)  # p_{k,t} - p_{j,t}: (B, T, K, K, pos_dim)
        dist = torch.sqrt(rel.float().square().sum(dim=-1, keepdim=True) + 1e-8).to(rel.dtype)
        margin = (self.contact_radius - dist) / max(self.contact_radius, 1e-4)
        geom_feat = torch.cat([rel, dist, margin], dim=-1)
        return rel, geom_feat

    def compute_cross_entity_gates(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute entity-level current-step gates g_{k <- j}^{(t)} of shape (B, T, K, K).

        Self-links (k == j) are strictly fixed to 1.0 (not parameterized or penalized).
        Cross-entity links (k != j) use [z_{k,t}, z_{j,t}] (Variant A) or
        [z_{k,t}, z_{j,t}, p_{k,t} - p_{j,t}] + radial geometry branch (Variant B).
        """
        B, T, K, D = x.shape
        x_q = x.unsqueeze(3).expand(B, T, K, K, D)  # target / receiver k
        x_k = x.unsqueeze(2).expand(B, T, K, K, D)  # source / sender j

        if self.variant == "variant_b":
            if pos is None:
                rel = torch.zeros(B, T, K, K, self.pos_dim, device=x.device, dtype=x.dtype)
                geom_feat = torch.zeros(B, T, K, K, self.pos_dim + 2, device=x.device, dtype=x.dtype)
            else:
                rel, geom_feat = self._compute_pair_geometry(pos.to(x.dtype))
            pair_feat = torch.cat([x_q, x_k, rel], dim=-1)
            gate_logits = self.gate_mlp(pair_feat) + self.dist_gate_mlp(geom_feat)
        else:
            pair_feat = torch.cat([x_q, x_k], dim=-1)
            gate_logits = self.gate_mlp(pair_feat)

        raw_gates = torch.sigmoid(gate_logits).squeeze(-1)  # (B, T, K, K)
        eye = torch.eye(K, device=x.device, dtype=torch.bool).view(1, 1, K, K)
        gates = torch.where(eye, torch.ones_like(raw_gates), raw_gates)
        return gates

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x:   (B, T, K, D) slot embeddings (after AdaLN normalization/modulation)
            pos: (B, T, K, pos_dim) optional 2D centroids aligned with slots
        Returns:
            out:        (B, T, K, D)
            off_gates:  (B, T, K*(K-1)) cross-entity gate values for sparsity loss & logging, or None
        """
        B, T, K, D = x.shape
        N = T * K
        H, dh = self.heads, self.dim_head

        qkv = self.to_qkv(x.reshape(B, N, D)).chunk(3, dim=-1)
        q, k, v = (t.view(B, N, H, dh).transpose(1, 2) for t in qkv)  # (B, H, N, dh)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # (B, H, N, N)

        # Causal mask in time: query (t_q, k_q) can attend to (t_k, k_k) iff t_k <= t_q
        t_idx = torch.arange(T, device=x.device)
        q_t = t_idx.repeat_interleave(K).unsqueeze(1)  # (N, 1)
        k_t = t_idx.repeat_interleave(K).unsqueeze(0)  # (1, N)
        causal_allowed = q_t >= k_t  # (N, N)
        scores = scores.masked_fill(~causal_allowed.view(1, 1, N, N), float("-inf"))

        raw_attn = torch.softmax(scores, dim=-1)  # (B, H, N, N)

        off_gates: torch.Tensor | None = None
        if self.gate_mlp is not None and K > 1:
            gates_4d = self.compute_cross_entity_gates(x, pos=pos)  # (B, T, K_q, K_k)
            gates_5d = gates_4d.unsqueeze(3).expand(B, T, K, T, K)  # (B, t_q, k_q, t_k, k_k)
            gate_mask = gates_5d.reshape(B, 1, N, N)

            # Pure self-history attention ensures strict zero cross-entity leakage when gate == 0
            k_idx = torch.arange(K, device=x.device).repeat(T)
            same_slot = (k_idx.unsqueeze(1) == k_idx.unsqueeze(0)).view(1, 1, N, N)
            self_allowed = causal_allowed.view(1, 1, N, N) & same_slot
            self_attn = torch.softmax(scores.masked_fill(~self_allowed, float("-inf")), dim=-1)

            cross_attn_raw = raw_attn * (~same_slot).to(raw_attn.dtype) * gate_mask
            cross_mass = cross_attn_raw.sum(dim=-1, keepdim=True)
            self_mass = (1.0 - cross_mass).clamp_min(0.0)
            attn = cross_attn_raw + self_mass * self_attn

            off_diag = ~torch.eye(K, device=x.device, dtype=torch.bool)
            off_gates = gates_4d[:, :, off_diag]  # (B, T, K*(K-1))
        else:
            attn = raw_attn

        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)  # (B, H, N, dh)

        # Variant B: inject gated nonlinear relative contact displacement features on cross-entity links
        if self.rel_pos_v is not None and pos is not None and K > 1:
            _, geom_feat = self._compute_pair_geometry(pos.to(x.dtype))  # (B, T, K, K, pos_dim+2)
            rel_v_pair = self.rel_pos_v(geom_feat).view(B, T, K, K, H, dh)
            off_diag_full = (
                ~torch.eye(K, device=x.device, dtype=torch.bool)
                .view(1, 1, K, 1, K)
                .expand(1, T, K, T, K)
                .reshape(1, 1, N, N)
            )
            cross_attn = attn * off_diag_full.to(attn.dtype)  # (B, H, N, N)
            cross_attn_sum = cross_attn.view(B, H, T, K, T, K).sum(dim=4)  # (B, H, T, K_q, K_k)
            rel_out = torch.einsum("b h t q k, b t q k h d -> b h t q d", cross_attn_sum, rel_v_pair)
            out = out + rel_out.reshape(B, H, N, dh)

        out = out.transpose(1, 2).contiguous().view(B, T, K, self.inner_dim)
        out = self.to_out(out.reshape(B, N, self.inner_dim)).view(B, T, K, D)
        return out, off_gates


class DenseFFN(nn.Module):
    def __init__(self, dim: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StateSwitchedMoEFFN(nn.Module):
    """State-conditioned Mixture-of-Experts FFN with R regime experts and dense soft routing.

    With R=4 and expert_mlp_dim = mlp_dim // R, total FFN parameter count matches DenseFFN.
    Returns (output, router_probs, stacked_expert_outputs) for orthogonality loss & regime logging.
    """

    def __init__(
        self,
        dim: int,
        mlp_dim: int = 2048,
        num_experts: int = 4,
        dropout: float = 0.0,
        router_temp: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_experts = num_experts
        self.expert_mlp_dim = max(32, mlp_dim // num_experts)
        self.router_temp = router_temp

        self.router = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, num_experts),
        )
        self.experts = nn.ModuleList(
            [DenseFFN(dim, self.expert_mlp_dim, dropout=dropout) for _ in range(num_experts)]
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (..., D) local post-attention slot representation u_{k,t}
        Returns:
            out:           (..., D) weighted mixture output
            probs:         (N, R) routing weights G_r(u_{k,t})
            expert_stack:  (N, R, D) per-expert outputs E_r(u_{k,t})
        """
        orig_shape = x.shape
        flat = x.reshape(-1, self.dim)  # (N, D)
        logits = self.router(flat) / self.router_temp
        probs = torch.softmax(logits, dim=-1)  # (N, R)

        expert_outs = [expert(flat) for expert in self.experts]  # R x (N, D)
        expert_stack = torch.stack(expert_outs, dim=1)  # (N, R, D)
        out = (probs.unsqueeze(-1) * expert_stack).sum(dim=1).view(*orig_shape)
        return out, probs, expert_stack


class FactoredConditionalBlock(nn.Module):
    """AdaLN-conditioned Transformer block supporting Baseline, Variant A, and Variant B."""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.1,
        variant: VariantType = "baseline",
        num_experts: int = 4,
        pos_dim: int = 2,
        num_slots: int = 1,
        action_slot_mode: ActionSlotMode = "broadcast",
        contact_radius: float = 50.0 / 256.0,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.num_slots = int(num_slots)
        self.action_slot_mode: ActionSlotMode = action_slot_mode
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = FactoredSparseAttention(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            variant=variant,
            pos_dim=pos_dim,
            contact_radius=contact_radius,
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

        if variant == "variant_b":
            self.ffn = StateSwitchedMoEFFN(
                dim=dim,
                mlp_dim=mlp_dim,
                num_experts=num_experts,
                dropout=dropout,
            )
        else:
            self.ffn = DenseFFN(dim=dim, mlp_dim=mlp_dim, dropout=dropout)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True),
        )
        # Initialize AdaLN modulation near zero for stable deep residual training
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

        if self.num_slots > 1 and self.action_slot_mode != "broadcast":
            # Passive slots use action-independent learned modulation & residual gates
            self.passive_adaLN = nn.Parameter(torch.zeros(1, 1, 1, 6 * dim))
            if self.action_slot_mode == "slot0":
                mask = torch.zeros(1, 1, self.num_slots, 1)
                mask[:, :, 0, :] = 1.0
                self.register_buffer("act_slot_mask", mask)
            elif self.action_slot_mode == "learned":
                self.act_slot_logits = nn.Parameter(torch.zeros(1, 1, self.num_slots, 1))
            else:
                raise ValueError(f"Unsupported action_slot_mode: {action_slot_mode!r}")

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Args:
            x:    (B, T, K, D)
            cond: (B, T, D) action conditioning per timestep
            pos:  (B, T, K, pos_dim) optional 2D centroids
        """
        act_mod = self.adaLN_modulation(cond).unsqueeze(2)  # (B, T, 1, 6*D)
        act_gate_diag: torch.Tensor | None = None
        if self.num_slots > 1 and self.action_slot_mode != "broadcast":
            if self.action_slot_mode == "slot0":
                act_gate = self.act_slot_mask
            else:
                act_gate = torch.sigmoid(self.act_slot_logits)
                act_gate_diag = act_gate.view(-1)  # (K,)
            mod = (act_gate * act_mod + (1.0 - act_gate) * self.passive_adaLN).chunk(6, dim=-1)
        else:
            mod = act_mod.chunk(6, dim=-1)

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod

        attn_in = _modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, off_gates = self.attn(attn_in, pos=pos)
        x = x + gate_msa * attn_out

        mlp_in = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        router_probs = None
        expert_stack = None
        if isinstance(self.ffn, StateSwitchedMoEFFN):
            mlp_out, router_probs, expert_stack = self.ffn(mlp_in)
        else:
            mlp_out = self.ffn(mlp_in)
        x = x + gate_mlp * mlp_out

        diag = {
            "gates": off_gates,
            "router_probs": router_probs,
            "expert_outputs": expert_stack,
            "act_gates": act_gate_diag,
        }
        return x, diag


class FactoredSlotPredictor(nn.Module):
    """Unified Causal AdaLN Predictor for Monolithic (K=1) and Factored-Slot Sparse-MoE (K>1)."""

    def __init__(
        self,
        num_slots: int,
        hidden_dim: int = 192,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        emb_dropout: float = 0.0,
        variant: VariantType = "baseline",
        num_experts: int = 4,
        pos_dim: int = 2,
        max_history: int = 16,
        action_slot_mode: ActionSlotMode = "broadcast",
        contact_radius: float = 50.0 / 256.0,
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.hidden_dim = hidden_dim
        self.variant = variant
        self.num_experts = num_experts
        self.action_slot_mode: ActionSlotMode = action_slot_mode
        self.contact_radius = float(contact_radius)

        self.time_pos_embed = nn.Parameter(torch.randn(1, max_history, 1, hidden_dim) * 0.02)
        self.slot_pos_embed = nn.Parameter(torch.randn(1, 1, num_slots, hidden_dim) * 0.02)
        self.drop = nn.Dropout(emb_dropout)

        self.blocks = nn.ModuleList(
            [
                FactoredConditionalBlock(
                    dim=hidden_dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                    variant=variant,
                    num_experts=num_experts,
                    pos_dim=pos_dim,
                    num_slots=num_slots,
                    action_slot_mode=action_slot_mode,
                    contact_radius=contact_radius,
                )
                for _ in range(depth)
            ]
        )
        self.norm_out = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.last_diagnostics: dict[str, list[torch.Tensor]] = {
            "gates": [],
            "router_probs": [],
            "expert_outputs": [],
            "act_gates": [],
        }

    def forward(
        self,
        tokens: torch.Tensor,
        act_emb: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            tokens:  (B, T, K, D) or (B, T, D) if K == 1
            act_emb: (B, T, D) action embedding per timestep
            pos:     (B, T, K, pos_dim) or None
        Returns:
            out:     same rank/shape structure as tokens: (B, T, K, D)
        """
        squeeze_slot = False
        if tokens.ndim == 3:
            tokens = tokens.unsqueeze(2)
            squeeze_slot = True

        B, T, K, D = tokens.shape
        assert K == self.num_slots, f"Expected {self.num_slots} slots, got {K}"
        if T > self.time_pos_embed.shape[1]:
            raise ValueError(f"Sequence length {T} exceeds max_history={self.time_pos_embed.shape[1]}")

        x = tokens + self.time_pos_embed[:, :T, :, :] + self.slot_pos_embed[:, :, :K, :]
        x = self.drop(x)

        gates_list: list[torch.Tensor] = []
        router_list: list[torch.Tensor] = []
        expert_list: list[torch.Tensor] = []
        act_gates_list: list[torch.Tensor] = []

        for block in self.blocks:
            x, diag = block(x, act_emb, pos=pos)
            if diag["gates"] is not None:
                gates_list.append(diag["gates"])
            if diag["router_probs"] is not None:
                router_list.append(diag["router_probs"])
            if diag["expert_outputs"] is not None:
                expert_list.append(diag["expert_outputs"])
            if diag["act_gates"] is not None:
                act_gates_list.append(diag["act_gates"])

        self.last_diagnostics = {
            "gates": gates_list,
            "router_probs": router_list,
            "expert_outputs": expert_list,
            "act_gates": act_gates_list,
        }

        out = self.norm_out(x)
        if squeeze_slot:
            return out.squeeze(2)
        return out
