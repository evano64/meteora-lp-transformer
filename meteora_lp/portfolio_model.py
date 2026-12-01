"""Politique DeepSets multi-pool (~1.5M parametres).

Encode chaque pool candidat, agrege le set (mean+max), concatene la position
courante/portefeuille, et produit :
- type d'action : keep / reposition / switch / withdraw ;
- pool cible (score par candidat) ;
- largeur de range (5 choix) ;
- side (5 choix) ;
- value.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PolicyOutput:
    type_logits: torch.Tensor
    cand_logits: torch.Tensor
    width_logits: torch.Tensor
    side_logits: torch.Tensor
    value: torch.Tensor


class PortfolioPolicy(nn.Module):
    def __init__(self, n_candidates_features: int = 18, n_global_features: int = 18,
                 d: int = 548, n_types: int = 4, n_widths: int = 5, n_sides: int = 5):
        super().__init__()
        self.n_candidates_features = n_candidates_features
        self.n_global_features = n_global_features
        self.d = d
        self.cand = nn.Sequential(
            nn.Linear(n_candidates_features, d), nn.LayerNorm(d), nn.GELU(),
            nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(),
        )
        self.glob = nn.Sequential(nn.Linear(n_global_features, d), nn.LayerNorm(d), nn.GELU())
        self.ctx = nn.Sequential(
            nn.Linear(3 * d, d), nn.GELU(),
            nn.Linear(d, d), nn.GELU(),
        )
        self.type_head = nn.Linear(d, n_types)
        self.width_head = nn.Linear(d, n_widths)
        self.side_head = nn.Linear(d, n_sides)
        self.value_head = nn.Linear(d, 1)
        self.cand_head = nn.Linear(d, 1)

    # Seuil minimal d'edge de fees pour autoriser une ouverture. C'est une
    # contrainte de risque, pas un choix de pool : le modele reste libre de
    # choisir le pool et de ne pas ouvrir.
    OPEN_FEE_MIN = 5e-5
    OPEN_VOL_MAX = 0.12
    OPEN_TAX_MAX = 0.3

    @classmethod
    def action_mask(cls, glob: torch.Tensor, cand: torch.Tensor | None = None) -> torch.Tensor:
        """Actions valides selon la position courante.

        - pas de position : open(1) si un candidat a un edge suffisant, sinon
          withdraw(3) ;
        - en range : keep(0) ou withdraw(3) ;
        - hors range : reposition(1), switch(2) si un candidat est ok, ou
          withdraw(3).
        """
        has = glob[:, 0] > 0.5
        inr = glob[:, 1] > 0.5
        mask = torch.zeros((glob.shape[0], 4), dtype=torch.bool, device=glob.device)
        if cand is None:
            any_ok = torch.ones(glob.shape[0], dtype=torch.bool, device=glob.device)
        else:
            fees = cand[:, :, 15]
            vol4 = cand[:, :, 4]
            tax = cand[:, :, 10]
            dead = cand[:, :, 12] > 0.5
            launch = cand[:, :, 11] > 0.5
            ok = ((fees > cls.OPEN_FEE_MIN) & ~dead & ~launch
                  & (tax < cls.OPEN_TAX_MAX) & (vol4 < cls.OPEN_VOL_MAX))
            any_ok = ok.any(dim=1)
        mask[:, 0] = has & inr
        mask[:, 1] = ((~has) & any_ok) | (has & ~inr)
        mask[:, 2] = has & ~inr & any_ok
        mask[:, 3] = True
        return mask

    def forward(self, cand: torch.Tensor, glob: torch.Tensor) -> PolicyOutput:
        # cand: B,K,F ; glob: B,P
        ce = self.cand(cand)
        ge = self.glob(glob)
        mean = ce.mean(dim=1)
        mx = ce.max(dim=1).values
        ctx = self.ctx(torch.cat([mean, mx, ge], dim=-1))
        cand_logits = self.cand_head(ce).squeeze(-1)
        # stabilite numerique : evite les NaN dans Categorical
        type_logits = torch.nan_to_num(self.type_head(ctx), nan=0.0).clamp(-30, 30)
        type_logits = type_logits.masked_fill(~self.action_mask(glob, cand), -1e9)
        return PolicyOutput(
            type_logits=type_logits,
            cand_logits=torch.nan_to_num(cand_logits, nan=0.0).clamp(-30, 30),
            width_logits=torch.nan_to_num(self.width_head(ctx), nan=0.0).clamp(-30, 30),
            side_logits=torch.nan_to_num(self.side_head(ctx), nan=0.0).clamp(-30, 30),
            value=torch.nan_to_num(self.value_head(ctx).squeeze(-1), nan=0.0).clamp(-50, 50),
        )

    @torch.no_grad()
    def act(self, cand: torch.Tensor, glob: torch.Tensor, deterministic: bool = False):
        out = self.forward(cand, glob)
        if deterministic:
            a_type = out.type_logits.argmax(-1)
            a_cand = out.cand_logits.argmax(-1)
            a_width = out.width_logits.argmax(-1)
            a_side = out.side_logits.argmax(-1)
            logp = torch.zeros(cand.shape[0], device=cand.device)
            ent = torch.zeros_like(logp)
            return (a_type, a_cand, a_width, a_side), logp, ent, out.value
        type_dist = torch.distributions.Categorical(logits=out.type_logits)
        a_type = type_dist.sample()
        cand_dist = torch.distributions.Categorical(logits=out.cand_logits)
        a_cand = cand_dist.sample()
        width_dist = torch.distributions.Categorical(logits=out.width_logits)
        a_width = width_dist.sample()
        side_dist = torch.distributions.Categorical(logits=out.side_logits)
        a_side = side_dist.sample()
        logp = type_dist.log_prob(a_type)
        ent = type_dist.entropy()
        is_switch = a_type == 2
        # type 1 = open quand il n'y a pas de position, ou reposition sinon.
        # Le candidat n'est utilise que pour un open ou un switch.
        use_cand = is_switch | ((a_type == 1) & (glob[:, 0] < 0.5))
        is_trade = (a_type == 1) | is_switch
        logp = logp + torch.where(use_cand, cand_dist.log_prob(a_cand), torch.zeros_like(logp))
        ent = ent + torch.where(use_cand, cand_dist.entropy(), torch.zeros_like(ent))
        logp = logp + torch.where(is_trade, width_dist.log_prob(a_width) + side_dist.log_prob(a_side), torch.zeros_like(logp))
        ent = ent + torch.where(is_trade, width_dist.entropy() + side_dist.entropy(), torch.zeros_like(ent))
        a_cand = torch.where(use_cand, a_cand, torch.zeros_like(a_cand))
        a_width = torch.where(is_trade, a_width, torch.zeros_like(a_width))
        a_side = torch.where(is_trade, a_side, torch.zeros_like(a_side))
        return (a_type, a_cand, a_width, a_side), logp, ent, out.value

    def evaluate_actions(self, cand, glob, actions):
        out = self.forward(cand, glob)
        a_type, a_cand, a_width, a_side = actions
        type_dist = torch.distributions.Categorical(logits=out.type_logits)
        cand_dist = torch.distributions.Categorical(logits=out.cand_logits)
        width_dist = torch.distributions.Categorical(logits=out.width_logits)
        side_dist = torch.distributions.Categorical(logits=out.side_logits)
        logp = type_dist.log_prob(a_type)
        ent = type_dist.entropy()
        is_switch = a_type == 2
        use_cand = is_switch | ((a_type == 1) & (glob[:, 0] < 0.5))
        is_trade = (a_type == 1) | is_switch
        logp = logp + torch.where(use_cand, cand_dist.log_prob(a_cand), torch.zeros_like(logp))
        ent = ent + torch.where(use_cand, cand_dist.entropy(), torch.zeros_like(ent))
        logp = logp + torch.where(is_trade, width_dist.log_prob(a_width) + side_dist.log_prob(a_side), torch.zeros_like(logp))
        ent = ent + torch.where(is_trade, width_dist.entropy() + side_dist.entropy(), torch.zeros_like(ent))
        return logp, ent, out.value

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
