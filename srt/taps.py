"""SRT read-out heads driven by externally captured backbone taps.

Phase-A (read-only) training never sends a gradient into the backbone, so the
heads only need the hidden states at the tap layers. `SRTTapHeads` holds the
same modules, under the same state-dict names, as `SRTAdapter` (community_head,
mah_heads, rrm, chain_predictor, ben) and runs the head half of
`SRTAdapter.forward(read_only=True, disable_injectors=True)` on taps produced
by any engine, for example the SGLang hook in flashnext/sglang_taps.py. A
checkpoint saved from it loads into `SRTAdapter.load_adapter` unchanged.

`windowed_divergence` is the long-context read-out: one MAH head evaluated
with its causal attention restricted to the last `window` positions, so the
contextual term at every position averages over the same span the head was
trained on (max_seq_len 512), in O(T * window) memory.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from srt.adapter import SRTAdapterOutput, _make_causal_mask
from srt.config import SRTConfig
from srt.modules.ben import BifurcationEstimationNetwork
from srt.modules.community import CommunityDiscoveryHead, CommunityOutput
from srt.modules.mah import MetapragmaticAttentionHead
from srt.modules.rrm import ReflexiveRecurrentModule


class SRTTapHeads(nn.Module):
    """The SRT heads of `SRTAdapter`, fed from a dict of tap tensors."""

    _ADAPTER_PREFIXES = (
        "community_head.", "mah_heads.", "rrm.", "chain_predictor.", "ben.",
    )

    def __init__(self, config: SRTConfig, d_backbone: int, num_layers: int) -> None:
        super().__init__()
        config.resolve_layer_indices(num_layers)
        self.config = config
        self.d_backbone = d_backbone
        self.num_layers = num_layers
        self.community_head = CommunityDiscoveryHead(config.community, d_backbone)
        self.mah_heads = nn.ModuleList([
            MetapragmaticAttentionHead(config.mah, d_backbone,
                                       d_community=config.community.d_community)
            for _ in config.mah_layer_indices
        ])
        self.rrm = ReflexiveRecurrentModule(
            config.rrm, d_divergence=config.mah.d_divergence, d_backbone=d_backbone)
        self.chain_predictor = nn.Linear(
            config.mah.d_divergence, config.mah.d_divergence, bias=False)
        self.ben = BifurcationEstimationNetwork(config.ben, d_meta=config.rrm.d_meta)

    @property
    def tap_layers(self) -> list[int]:
        return sorted({self.config.community_layer_idx, *self.config.mah_layer_indices})

    def forward(
        self,
        taps: dict[int, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> SRTAdapterOutput:
        """Run the heads on taps {layer: (B, T, d_backbone)} (right padded).

        Mirrors SRTAdapter.forward(read_only=True, disable_injectors=True): the
        community vector comes from the community-layer tap, each MAH head reads
        its layer's tap conditioned on it, the RRM integrates the divergences
        and BEN reads the meta-state. Injections are computed for the
        diagnostics and the (zero-weight) regulariser but never applied.
        """
        c = self.config
        ref = taps[c.mah_layer_indices[0]]
        B, T, _ = ref.shape
        dtype = next(self.parameters()).dtype
        causal = _make_causal_mask(T, dtype, ref.device)

        comm = self.community_head(taps[c.community_layer_idx].to(dtype), attention_mask)
        cvec = comm.vector
        divergences: list[torch.Tensor] = []
        injections: list[torch.Tensor] = []
        meta = None
        for i, L in enumerate(c.mah_layer_indices):
            tap = taps[L].to(dtype)
            div = self.mah_heads[i](tap, community_vec=cvec, causal_mask=causal).divergence
            divergences.append(div)
            meta = self.rrm.step(div, meta)
            if L in c.rrm_inject_indices:
                injections.append(self.rrm.inject(meta, tap))

        ben_out = self.ben(meta) if meta is not None else None
        chain_res = None
        if len(divergences) >= 2:
            acc = torch.zeros(B, T, dtype=divergences[0].dtype, device=divergences[0].device)
            for i in range(len(divergences) - 1):
                pred = self.chain_predictor(divergences[i])
                acc = acc + (pred - divergences[i + 1]).pow(2).mean(dim=-1)
            chain_res = acc / (len(divergences) - 1)
        return SRTAdapterOutput(
            logits=None, ce_loss=None, divergences=divergences, injections=injections,
            ben_output=ben_out, community_output=comm, meta_state=meta,
            chain_residual_per_token=chain_res,
        )

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items()
                if k.startswith(self._ADAPTER_PREFIXES)}


@torch.no_grad()
def community_vector(head: CommunityDiscoveryHead, pooled_mean: torch.Tensor) -> CommunityOutput:
    """Community output from an already pooled (B, d) mean of the community tap.

    The head mean-pools its tap over the sequence before encoding; for long
    contexts the pooled mean is accumulated outside (sum over chunks / count)
    and passed here as a length-1 sequence, which pools to itself.
    """
    return head(pooled_mean[:, None, :], None)


@torch.no_grad()
def windowed_divergence(
    head: MetapragmaticAttentionHead,
    hidden: torch.Tensor,
    community_vec: torch.Tensor | None,
    window: int = 512,
    query_start: int = 0,
    block: int = 1024,
) -> torch.Tensor:
    """Divergence of one MAH head with a sliding causal attention window.

    hidden: (T, d_backbone) states of one sequence at the head's layer.
    Position t attends to positions max(0, t - window + 1) .. t, so every
    position sees at most `window` keys, the training span. Returns the
    divergence vectors (T - query_start, d_divergence) for positions
    query_start .. T-1 (earlier positions are only used as keys).
    Equal to head(...) on the full sequence whenever T <= window.
    """
    dtype = head.interp_proj.weight.dtype
    T = hidden.shape[0]
    H, hd = head.num_heads, head.head_dim
    lo = max(0, query_start - window + 1)
    interp = head.interp_proj(hidden[lo:].to(dtype))
    if community_vec is not None and head.comm_proj is not None:
        interp = interp + head.comm_proj(community_vec.to(dtype)).reshape(1, -1)
    k = head.k_proj(interp).view(-1, H, hd).transpose(0, 1)  # (H, T', hd)
    v = head.v_proj(interp).view(-1, H, hd).transpose(0, 1)
    out = []
    for qs in range(query_start, T, block):
        qe = min(T, qs + block)
        ks = max(0, qs - window + 1)
        q = head.q_proj(interp[qs - lo:qe - lo]).view(-1, H, hd).transpose(0, 1)
        kk, vv = k[:, ks - lo:qe - lo], v[:, ks - lo:qe - lo]
        qi = torch.arange(qs, qe, device=hidden.device)[:, None]
        ki = torch.arange(ks, qe, device=hidden.device)[None, :]
        allowed = (ki <= qi) & (qi - ki < window)
        ctx = F.scaled_dot_product_attention(q, kk, vv, attn_mask=allowed[None])
        ctx = head.out_proj(ctx.transpose(0, 1).reshape(qe - qs, -1))
        out.append(head.div_proj(interp[qs - lo:qe - lo] - ctx))
    return torch.cat(out, 0) if out else interp.new_zeros(0, head.div_proj.out_features)


def check_windowed(head: MetapragmaticAttentionHead, T: int = 300, d: int | None = None,
                   window: int = 512, seed: int = 0) -> float:
    """Max |windowed - full| on a random sequence shorter than the window (should be ~0)."""
    g = torch.Generator().manual_seed(seed)
    d = d or head.interp_proj.in_features
    h = torch.randn(T, d, generator=g)
    cv = None
    if head.comm_proj is not None:
        cv = torch.randn(1, head.comm_proj.in_features, generator=g)
    head = head.eval()
    with torch.no_grad():
        full = head(h[None], community_vec=cv,
                    causal_mask=_make_causal_mask(T, h.dtype, h.device)).divergence[0]
        win = windowed_divergence(head, h, cv, window=window, block=97)
    return float((full - win).abs().max())
