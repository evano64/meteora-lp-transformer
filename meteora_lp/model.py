"""Politique transformer causale : a chaque decision, lit tout l'historique et choisit une action LP.

Une passe avant sur une trajectoire [B, L, F] donne les logits et la valeur a chaque position t,
en ne voyant que les positions <= t (masque causal). L'entrainement et l'inference
sont donc identiques : a la decision t, le modele n'a acces qu'au passe.

La tete predictive auxiliaire est optionnelle : `predictive_config=None` (defaut)
conserve exactement l'architecture et le `state_dict` historiques. Activee, elle
lit le latent de `self.norm` et ne participe pas a l'action.
"""

from __future__ import annotations

import torch
from torch import nn

from meteora_lp.actions_v2 import FACTORIZED_HEAD_SIZES
from meteora_lp.predictive import PredictiveConfig, PredictiveHead


class LPTransformer(nn.Module):
    def __init__(
        self,
        n_features: int,
        max_len: int = 289,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ff_dim: int = 512,
        head_sizes: tuple[int, ...] | None = None,
        predictive_config: PredictiveConfig | dict | None = None,
        width_mask: int | None = None,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.n_features = int(n_features)
        # Contrainte optionnelle sur la tete width (index 7 = 35 % dans l'espace
        # v2). Utile pour eviter les simulations trop lentes en PPO. None = aucune
        # contrainte (checkpoints BC legacy).
        self.width_mask = None if width_mask is None else int(width_mask)
        # Politique v2 par defaut : 7 tetes factorisees
        # (kind, slot, width, side, shape, allocation, fraction).
        # Les anciens checkpoints 4 tetes doivent passer ``head_sizes`` explicitement.
        self.head_sizes = tuple(FACTORIZED_HEAD_SIZES if head_sizes is None else head_sizes)
        if not self.head_sizes or any(size <= 0 for size in self.head_sizes):
            raise ValueError("head_sizes doit contenir des tailles strictement positives")
        if self.width_mask is not None and (
            len(self.head_sizes) <= 2
            or not 0 <= self.width_mask < self.head_sizes[2]
        ):
            raise ValueError(
                f"width_mask={self.width_mask} invalide pour head_sizes={self.head_sizes}"
            )
        self.in_proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList(nn.Linear(d_model, size) for size in self.head_sizes)
        self.value = nn.Linear(d_model, 1)
        # Optionnel : enregistre comme sous-module, donc sauve dans le state_dict
        # uniquement quand il est active. `None` preserve les checkpoints legacy.
        if isinstance(predictive_config, dict):
            predictive_config = PredictiveConfig(**predictive_config)
        self.predictive_config = predictive_config
        self.predictive_head: PredictiveHead | None = (
            PredictiveHead(d_model, predictive_config) if predictive_config is not None else None
        )
        mask = torch.triu(torch.full((max_len, max_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(
        self,
        seq: torch.Tensor,
        return_hidden: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor] | tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Logits, valeur et, si demande, le latent post-`norm` (entree de la tete predictive)."""
        length = seq.size(1)
        hidden = self.in_proj(seq) + self.pos[:, :length]
        hidden = self.encoder(hidden, mask=self.causal_mask[:length, :length], is_causal=True)
        hidden = self.norm(hidden)
        logits = [head(hidden) for head in self.heads]
        if self.width_mask is not None:
            logits[2] = logits[2].clone()
            logits[2][..., self.width_mask] = -1e9
        value = self.value(hidden).squeeze(-1)
        if return_hidden:
            return logits, value, hidden
        return logits, value

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Ignore les poids predictifs quand le modele courant n'a pas de tete.

        Rend les checkpoints predictifs lisibles par les scripts d'evaluation
        historiques (`LPTransformer` construite sans `predictive_config`) sans
        modifier leur code. Le chargement strict reste applique a toutes les
        autres cles.
        """
        if self.predictive_head is None:
            state_dict = {
                key: value
                for key, value in state_dict.items()
                if not key.startswith("predictive_head.")
            }
        return super().load_state_dict(state_dict, strict=strict, assign=assign)
