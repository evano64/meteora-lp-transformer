# Generateur synthetique v2 — calibration realiste

Fichier : `meteora_lp/synthetic_v2.py`
CLI : `scripts/generate_synthetic_v2.py`
Validation : `scripts/validate_synthetic_v2.py`

## Ce que le generateur produit

Chaque episode = 288 barres de 5 min (24 h), format compatible
`RealBarsDataset` (`bars.jsonl` + `index.pkl` + `meta.json`), plus
`panels.jsonl` pour l'agent de portefeuille (K pools par episode).

Le generateur modelise :

- **facteur marche commun** (correlation entre pools) + idio ;
- volatilite stochastique, regimes calme/normal/hype, sauts Student-t ;
- tendance / range / pump / dump, cycle de vie (hype qui s'eteint) ;
- volume et swaps autocorreles, spikes, pools morts ;
- **fees variables** : base fee + composante volatilite + spikes de fees ;
- TVL, bin step, decimals, taxe de transfert, launchpad, rug ;
- panneaux K pools partageant le meme facteur marche.

## Calibration vs reel — pools actifs

Comparaison sur les episodes actifs (`zero_vol < 0.5`), 2 500 episodes reels
vs 1 000 synthetiques :

| Metrique | Reel p10 / p50 / p90 / mean | Synthetique p10 / p50 / p90 / mean |
|---|---|---|
| vol 5 min | 0,0023 / **0,0208** / 0,0798 / 0,0315 | 0,0086 / **0,0197** / 0,0732 / 0,0315 |
| jump freq | 0 / **0,0035** / 0,0070 / 0,0027 | 0 / **0,0035** / 0,0070 / 0,0023 |
| kurtosis | 4,5 / 8,1 / 22,1 / 12,6 | 4,3 / 6,7 / 32,6 / 22,4 |
| day return | -0,49 / -0,02 / 0,68 / 0,40 | -0,53 / 0,00 / 0,88 / 0,32 |
| drawdown | 0,036 / **0,287** / 0,770 / 0,343 | 0,113 / **0,294** / 0,745 / 0,361 |
| log volume | 0,30 / **1,93** / 4,36 / 2,14 | 0,36 / **1,61** / 4,22 / 2,03 |
| log fees | 0,0017 / 0,040 / 0,490 / 0,148 | 0,0048 / 0,055 / 0,841 / 0,246 |
| swaps | 1,02 / **1,70** / 3,39 / 1,98 | 0,25 / **1,31** / 3,89 / 1,72 |
| fee rate | 0,0005 / 0,0109 / 0,0376 / 0,0164 | 0,0052 / 0,0147 / 0,0321 / 0,0173 |
| range 24 h | 0,056 / **0,468** / 2,659 / 1,514 | 0,219 / **0,500** / 1,828 / 1,323 |

Les distributions principales (vol, jumps, drawdown, volume, range) sont
proches. Les écarts restants :

- **autocorrelation des |returns|** : reel 0,13 vs synthetique 0,03 — le
  clustering de volatilite est encore trop faible ;
- **queues** : kurtosis synthetique plus elevee (surtout p90) ;
- **fees actives** : ~1,4x trop elevees en niveau ;
- **swaps** : legerement trop bas ;
- **TVL** : la TVL API reelle est tres bruitee/stale ; le synthetique utilise
  une TVL de design plus propre. Le nouvel env devra traiter la TVL avec
  prudence (floor, cap, position < 1 % du TVL).

## Ce qui est deja realiste

- 72–78 % de pools morts/faibles, comme le reel ;
- zero-volume, volume intermittent, spikes ;
- fees qui bougent avec la volatilite et spikes ;
- pumps/dumps, rug, taxe, launchpad ;
- correlation inter-pools via le facteur marche ;
- drawdown et range comparables.

## Comment generer plus gros

```bash
# smoke : 1 000 episodes, ~87 Mo
python scripts/generate_synthetic_v2.py --out runs/synthetic_v2_smoke --groups 200 --k 5 --seed 0

# x10 : 10 000 episodes, ~870 Mo
python scripts/generate_synthetic_v2.py --out runs/synthetic_v2_x10 --groups 2000 --k 5 --seed 1

# x100 : 100 000 episodes, ~8,7 Go
python scripts/generate_synthetic_v2.py --out runs/synthetic_v2_x100 --groups 20000 --k 5 --seed 2

# 10x le reel (540k episodes) : ~47 Go
python scripts/generate_synthetic_v2.py --out runs/synthetic_v2_real10 --groups 108000 --k 5 --seed 3
```

Le disque local a ~889 Go libres : 10x le reel tient largement, 50x (~235 Go)
aussi, 100x (~470 Go) est la limite confortable. Au-dela, passer en cloud.

## Utilisation pour l'agent

- `bars.jsonl` + `index.pkl` : compatible `RealBarsDataset`.
- `meta.json` : `tvl`, `tax_bps`, `launchpad`, `rug`, `dead`.
- `panels.jsonl` : K pools par episode, pour l'env multi-pool.

## Limites

- Ce n'est pas le reel 2026 : narratives, holders, MEV, launchpads et
  microstructure exacte ne sont pas modelises.
- Le fine-tuning 2026 restera necessaire ; le synthetique sert a la
  robustesse, aux regimes et aux stress tests.
- Le generateur doit etre ameliore sur l'autocorrelation et les fees actives
  avant de servir de base unique.

## Lots de test reels (7 x 10 pools)

Les lots de test sont dans `reports/strategy_2026/test_sets_7x10/` :

- `manifest.json` : 7 lots, 70 pools uniques, stats par pool ;
- `reserved_pools.txt` : 70 pools a exclure de l'entrainement ;
- `README.md` : tableau des lots.

| Lot | Type | Vol5 med | Range med | Out35 | Fee rate |
|---|---|---:|---:|---:|---:|
| extreme | extreme | 0,136 | 1,737 | 0,632 | 3,03 % |
| normal | normal | 0,033 | 0,626 | 0,406 | 3,39 % |
| stable | stable | 0,0065 | 0,193 | 0,043 | 0,27 % |
| mixed_1 | mixte | 0,023 | 0,506 | 0,605 | 2,67 % |
| mixed_2 | mixte | 0,022 | 0,510 | 0,473 | 2,58 % |
| mixed_3 | mixte | 0,018 | 0,343 | 0,372 | 2,62 % |
| mixed_4 | mixte | 0,030 | 0,683 | 0,487 | 2,76 % |

## Capacite de stockage

- Disque externe : `/data/meteora`, 3,6 To, ~3,5 To libres.
- HDD 2,5" USB : stockage/archive, pas d'entrainement direct.
- NVMe : 884 Go libres ; dataset actif 500 Go copie dessus pour le training.
- 500 Go ≈ 5,75 M episodes ; 10 M ≈ 870 Go ; 30 M ≈ 2,6 To ; 100 M ≈ 8,7 To
  (streaming/cloud necessaire).

## Etat

- Generateur v2 : `meteora_lp/synthetic_v2.py`.
- CLI : `scripts/generate_synthetic_v2.py`, `_shard.py`, `_parallel.py`.
- Validation : `scripts/validate_synthetic_v2.py`.
- Dashboard : `scripts/progress_server.py` (http://127.0.0.1:8090).
- Generation 500 Go sur SSD en cours au moment de ce rapport.
