# Univers DLMM — combien de tokens/pools disponibles ?

Source : API Meteora DLMM (`https://dlmm.datapi.meteora.ag/pools`), snapshot
du **2026-11-30**. Les 5 000 premiers pools par volume 24 h sont sauvegardes
dans `pools_top5000.json`.

## Chiffres bruts

- **137 955 pools** DLMM au total.
- Top 5 000 par volume 24 h : **2 728 tokens uniques** en `token_x`,
  **2 077 tokens SOL-quotes**, 3 528 paires uniques.
- Le reste (132 955 pools) est la longue traine, avec TVL/volume proches de 0.

## Univers liquide

| Filtre | Pools | Tokens uniques | Dont SOL-quotes (tokens) |
|---|---:|---:|---:|
| TVL >= 1 k$ | 931 | 434 | 332 |
| TVL >= 10 k$ | 408 | 199 | 136 |
| TVL >= 50 k$ | 180 | 104 | 58 |
| TVL >= 100 k$ | 125 | 70 | 37 |
| **TVL >= 10 k$ et vol 24 h >= 10 k$** | **197** | **111** | **74** |
| TVL >= 50 k$ et vol 24 h >= 50 k$ | 94 | 57 | 39 |
| TVL >= 100 k$ et vol 24 h >= 100 k$ | 59 | 36 | 23 |

Sur les 197 pools liquides (10 k$/10 k$) : **101 SOL**, 72 USDC, 24 autre
quote. Sur les 94 pools (50 k$/50 k$) : 48 SOL, 38 USDC, 8 autre.

## Distribution des pools liquides

- `bin_step` : 20 (34), 100 (32), 50 (29), 80 (26), 10 (16), 1 (15),
  15 (10), 4 (9), 200 (5), 8 (4), 2 (3), 5 (3).
- `base_fee_pct` : 0,20 % (38), 0,01 % (23), 0,10 % (20), 1,00 % (18),
  0,04 % (14), 0,15 % (11), 0,25 % (11), 2,00 % (9), 0,30 % (9)...
- Pool liquide median : TVL **102 k$**, volume 24 h **75 k$**, fees 24 h
  **147 $**, soit **0,132 %/jour de fee/TVL**. Tous les pools liquides ont
  des fees > 0 sur 24 h.

## Ce que ca change pour le modele

- Le selecteur n'a pas besoin des 137 955 pools : l'univers utile est
  **~100-200 pools liquides**, dont **~100 SOL-quotes**. Le top-5 se choisit
  dans cet ensemble, pas dans la longue traine.
- Les **312 pools test** du dataset 2024-2025 sont dans la bonne echelle
  (quelques centaines), mais ils ne sont pas le marche 2026. Il faut
  **rafraichir/retrainer** le selecteur sur les pools actuels.
- L'API donne en live `tvl`, `volume`, `fees`, `bin_step`, `base_fee_pct`,
  `apr` : les features du selecteur (fee yield, turnover, volatilite) sont
  disponibles. Les bougies 5 min se recuperent via GeckoTerminal par pool.
- Le `bin_step` et les fees sont tres divers (1 a 200 bp, 0,01 a 2 %). Le
  modele doit voir ces features ; un modele entraine sur un seul regime de
  bin_step/fee ne generalise pas.
- La quote USDC represente ~37 % des pools liquides. Le modele actuel est
  entraine en **token/SOL** ; les pools USDC demandent une conversion ou un
  retrain separe.

## Conclusion

Oui, il y a **beaucoup de tokens** sur DLMM (2 728 dans le top 5 000), mais
seulement **~200 pools vraiment liquides** et **~100 SOL-quotes**. C'est
largement suffisant pour un top-5, et c'est la que le selecteur doit
travailler. Le goulot n'est pas le nombre de tokens, c'est la **qualite des
donnees 5 min** et le **retrain sur le marche actuel**.

Fichier brut : `runs/dlmm_universe/pools_top5000.json`.
