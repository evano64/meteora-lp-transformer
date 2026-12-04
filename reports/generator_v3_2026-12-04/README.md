# Generateur synthetique v3 — dataset 500 Go corrige

Date : 2026-12-04

## Pourquoi v3

Le v2 apprenait au modele un marche qui ressemblait au reel sur les moyennes,
mais pas sur les dependances temporelles, les queues ni le rendement des fees.
Les principaux biais mesures :

- autocorrelation des `|returns|` : **0,03** (v2) vs **0,13** (reel) ;
- kurtosis : **22,4** (v2) vs **12,6** (reel) ;
- rendement fees/TVL actif sous-estime, compense par un `fee_scale=10` dans
  l'environnement ;
- TVL de design trop haute et peu bruitee ;
- parametres de sauts `jump_rate` / `jump_scale` presents dans le `PoolSpec`
  mais **jamais utilises** dans la generation des prix.

## Corrections v3

- GARCH de marche et de pool plus persistant (volatility clustering).
- Sauts de pool effectivement appliques, avec queues plus lourdes.
- TVL abaissee et rendement fees/TVL calibre sur le reel.
- Fees autocorrelees, spikes de fees moins extremes.
- Volume, swaps et activite marche couples au facteur commun.
- `FEE_CAL=1.0`, `VOL_CAL=0.85`, `VOL_SCALE=0.55` : plus de multiplicateur 10x
  cote environnement.
- Format identique : `bars.jsonl`, `index.pkl`, `panels.jsonl`, `meta.json`.

## Calibration (smoke v3, 5 000 episodes, pools actifs)

Valeurs de calibration avant la generation complete :

| Metrique | Reel (p50 / moyenne) | v3 (p50 / moyenne) |
|---|---:|---:|
| `sd` 5 min | 0,0208 / 0,0315 | 0,0233 / 0,0341 |
| `jump` > 5σ | 0,00348 / 0,00273 | 0,00000 / 0,00140 |
| autocorr `|ret|` | 0,131 / 0,151 | 0,110 / 0,125 |
| kurtosis | 8,14 / 12,65 | 5,11 / 14,19 |
| drawdown | 0,287 / 0,343 | 0,297 / 0,383 |
| `log(volume)` | 1,93 / 2,14 | 1,92 / 2,21 |
| `log(fees)` | 0,040 / 0,148 | 0,059 / 0,233 |
| swaps | 1,70 / 1,98 | 1,56 / 2,02 |
| fee rate | 0,0109 / 0,0164 | 0,0110 / 0,0135 |
| rendement fees/TVL actif | 0,164 / 1,213 | 0,141 / 0,461 |

Le taux de sauts reste under-represente (~0,5x), mais l'autocorrelation, la
kurtosis, le volume, les swaps et le rendement fees/TVL sont maintenant dans
la bonne zone. Le rendement fees/TVL median actif est proche du reel, ce qui
justifie `fee_scale=1.0` au lieu de 10.

## Validation du dataset complet (shard_00, 2 000 episodes)

| Metrique | Reel (p50 / moyenne) | v3 full (p50 / moyenne) |
|---|---:|---:|
| `sd` 5 min | 0,0208 / 0,0315 | 0,0259 / 0,0382 |
| `jump` > 5σ | 0,00348 / 0,00273 | 0,00000 / 0,00137 |
| autocorr `|ret|` | 0,131 / 0,151 | 0,113 / 0,128 |
| kurtosis | 8,14 / 12,65 | 5,47 / 11,58 |
| drawdown | 0,287 / 0,343 | 0,354 / 0,402 |
| `log(volume)` | 1,93 / 2,14 | 1,78 / 2,17 |
| `log(fees)` | 0,040 / 0,148 | 0,056 / 0,255 |
| swaps | 1,70 / 1,98 | 1,40 / 1,98 |
| fee rate | 0,0109 / 0,0164 | 0,0115 / 0,0140 |
| rendement fees/TVL actif | 0,164 / 1,213 | 0,131 / 0,469 |

Les gros biais v2 sont corriges : autocorrelation 0,128 vs 0,151, kurtosis
11,6 vs 12,7, swaps et fee rate proches. Les gaps residuels sont la volatilite
(~+20 %), le drawdown (~+17 %) et les queues de fees/TVL (p90 synthetique
~1,05 vs 2,72 reel). Le rendement fees/TVL median actif est legerement
conservateur (13,1 %/j vs 16,4 %/j), donc `fee_scale=1.0` est le bon ordre de
grandeur.

## Dataset genere

- Chemin : `/home/legrandmonarqque/meteora-data/synthetic_v3_500gb`
- Volume demande : **5 750 000 episodes**, soit **1 150 000 panels K=5**
- 16 shards, 359 375 episodes par shard
- Taille generee : **473 Go** (504 949 764 986 octets, 470,27 GiB)
- Duree de generation : **3 188 s** (~53 min)
- Graine : `3000`
- Verification : `CHECK OK` (16 shards, 5 750 000 episodes, 1 650 600 000
  barres, 1 150 000 panels, aucun log en erreur).
- Ancien dataset v2 (474 Go) supprime ; son manifest est archive dans
  `reports/datasets/synthetic_v2_500gb_manifest.json`.

Commande :

```bash
/home/legrandmonarqque/mg2/bin/python scripts/generate_synthetic_v3_parallel.py \
  --out /home/legrandmonarqque/meteora-data/synthetic_v3_500gb \
  --episodes 5750000 --shards 16 --k 5 --seed 3000
```

## Impact entrainement

- `PanelDataset` utilise maintenant `fee_scale=1.0` par defaut.
- `scripts/train_portfolio_ppo.py` expose `--fee-scale` (v3=1.0, v2=10.0).
- `scripts/start_portfolio_epoch.sh` pointe sur v3 et ne reprend plus
  automatiquement le checkpoint v2.
- Les autres scripts qui pointaient sur `synthetic_v2_500gb` ont ete mis a
  jour vers `synthetic_v3_500gb`.

## Prochaine etape

1. ~~Valider un shard complet avec `scripts/validate_synthetic_v2.py`.~~
2. Entrainer un nouveau PPO 825k **from scratch** sur v3.
3. Comparer au meilleur checkpoint v2 sur le test reel **K=5 aligne**.
4. Ne scaler 10M/50M/100M qu'apres un `NET_t5` reel positif.
