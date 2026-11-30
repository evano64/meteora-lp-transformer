# Agent `evaluation` — harness walk-forward sur le split test

## Objectif et périmètre

Construire un harness d'évaluation réutilisable pour les checkpoints du projet,
sur le split `test` de `runs/selected_dataset` (34 tokens), avec :

- évaluation **hors entraînement** (aucun token `train`/`val`) ;
- **walk-forward** : folds temporels indépendants par token ;
- **3 seeds** par token/fold et agrégats médiane/moyenne/percentiles ;
- métriques de risque et de décomposition : PnL, PnL vs HODL, frais, coûts,
  IL, repositions, in-range, max drawdown, % d'épisodes négatifs, temps sous
  l'eau, temps de breakeven ;
- baselines HODL 100 % token, no-trade 50/50, fixed range 20 %, periodic 1h,
  random ;
- sorties JSON + Markdown + CSV optionnel.

Aucun fichier coeur n'a été modifié. Seuls les fichiers du périmètre ont été
créés/modifiés :

- `scripts/evaluate_selected.py`
- `scripts/eval_report.py`
- `tests/test_eval_selected.py`
- `AGENT_REPORT.md`

Les sorties de test sont dans `runs_agent/` (symlink `runs/` non modifié).

## Choix de conception

### Sélection des tokens

`load_manifest` + `select_token_entries` filtrent strictement
`entry["split"] == "test"`. Les entrées sont triées par nom puis pool, ce qui
rend `--limit` reproductible. `--token` permet un filtre nom/adresse.
Un token dont le fichier est absent ou dont la fenêtre est trop courte est
ignoré et tracé dans `errors`, sans interrompre le run.

Le manifest contient 119 tokens sélectionnés, 115 collectés :
66 `train` collectés, 15 `val`, 34 `test`. Les 4 échecs de collecte sont des
tokens `train` ; le split test est complet.

### Walk-forward

`split_segments(bars, segment_bars, min_bars)` découpe chaque token en folds
`[start, end)` :

- taille par défaut : `--segment-days 5` → 1440 bougies 5 min ;
- dernier fold trop court fusionné avec le précédent ;
- fenêtre entière < `--min-segment-bars` (défaut 72) → token ignoré ;
- chaque fold est un épisode indépendant : reset de l'environnement, capital
  réinitialisé, aucune position transportée. Les folds sont donc des mesures
  walk-forward séparées, pas un portefeuille composé.

Avec `--segment-days 1`, on obtient des folds journaliers (288 décisions),
ce qui correspond exactement à la longueur d'entraînement des checkpoints.

### Environnement réel

Pour chaque fold :

- chemin de prix 5 min réel (`benchmark_top_tokens.path_from`) ;
- `EnvConfig` avec `pool_params_override`, `p0_sol_fixed`, `tvl_sol_fixed`,
  `retail_rate_fixed=0.01`, `priority_micro_fixed=100000`,
  `synthetic_bg=False` par défaut ;
- bins on-chain du snapshot, **recentrés** au prix de début de fold
  (`recenter_bins`) : le snapshot est pris à la fin de la fenêtre, on estime
  son bin actif avec le dernier close et on translate les identifiants. Sans
  recentrage (`--no-recenter-bins`), le snapshot reste à sa position
  d'origine, ce qui peut vider le range autour du prix du fold ;
- frais externes injectés bougie par bougie (le `fee_scale` interne de l'env
  est quasi nul pour éviter le double comptage).

### Modèle de frais

Trois modes (`--fee-mode`) :

1. **`tvl_cap` (défaut, conservateur)** : même formule de champ moyen que le
   benchmark, mais la part de l'agent est bornée par
   `capital / (tvl + capital)`. C'est l'hypothèse recommandée dans le README
   face au snapshot statique qui surestime fortement la part de l'agent.
2. **`range` (historique, borne haute)** : part = valeur position /
   (valeur de la liquidité du range + valeur position), avec un plancher par
   bin manquant. Reproduit le modèle du benchmark initial ; donne des frais
   irréalistes sur certains tokens (voir résultats).
3. **`perbin`** : répartition du volume de la bougie sur les bins traversés,
   avec la part réelle par bin. Plus lent, utile en sensibilité.

La formule est `volume_réel / prix_SOL × fee_rate × part_LP × part_agent ×
overlap_du_range`.

### Capital et gas

Par défaut :

- capital de trading = `capital_sol_fixed` du checkpoint (souvent 1.1908 SOL) ;
- gas = `max(gas_sol du checkpoint, 0.3)`.

Pourquoi 0.3 SOL ? Une position 20 % avec 70 bins peut nécessiter 2 BinArray :
loyer `POSITION_RENT + 2 × BIN_ARRAY_RENT ≈ 0.2004 SOL`. Avec 0.2 SOL de gas,
`fixed_range_20pct` ne peut jamais ouvrir sur certains folds. Le défaut 0.3
rend la baseline réalisable ; `--gas-sol 0.2` reproduit l'ancien réglage à
100 $, avec le risque d'une baseline sans position. Ce compromis est explicite
dans les limites.

`affordable_width_index` fait aussi retomber `fixed_range_20pct` sur la plus
grande largeur réalisable si le gas ne couvre pas 20 % ; la largeur effective
est stockée dans chaque épisode (`effective_width_pct`).

### Métriques

Pour chaque épisode :

- `final_pnl_pct = 100 × (equity_finale / h0 − 1)`, avec `h0` = capital +
  gas initial ;
- `excess_vs_hodl_pct = 100 × (equity − hodl_50_50) / h0` ;
- `hodl_pnl_pct`, `token_hold_pnl_pct` (100 % token) et
  `excess_vs_token_hold_pct` ;
- `fees_pct` = frais externes + frais internes, en % de `h0` ;
- `costs_pct` = `(gas0 − gas_final − rent_locked)` en % de `h0` (frais de
  transaction et loyers non récupérables) ;
- `il_pct` = résidu signé de la décomposition exacte
  `excès = frais − coûts − IL` (positif = perte de divergence) ;
- `repositions`, `in_range_pct`, `in_range_when_open_pct`, `position_pct` ;
- `max_drawdown_pct` (magnitude positive), `underwater_pct`,
  `underwater_hours`, `time_to_breakeven_hours`, `breakeven_reached` ;
- `fee_share_cap_pct` (part de TVL utilisée comme plafond).

Agrégats :

- par politique : nombre d'épisodes, médiane, moyenne, moyenne trimmée 5-95,
  p05/p95, % profitable, % d'épisodes négatifs, % > HODL, frais/coûts/IL
  médians, repositions, in-range, drawdown, temps sous l'eau, % breakeven,
  temps de breakeven médian ;
- par pool : mêmes agrégats, plus poids égal par pool dans le rapport ;
- par fold relatif (`J+0 → J+5`, etc.) : évolution walk-forward.

### Baselines

- `hodl_token` : 100 % du capital de trading en token au début du fold, gaz
  conservé ;
- `no_trade` : 50/50 token/SOL, référence HODL de l'environnement ;
- `fixed_range_20pct` : ouverture d'un range 20 % au premier pas, puis keep ;
- `periodic_1h` : reposition toutes les 12 décisions (1 h) ;
- `random` : actions uniformes sur les têtes ;
- `transformer` / `transformer_argmax` : checkpoint, échantillonnage ou argmax.

Les baselines HODL/no-trade sont analytiques et déterministes ; elles sont
dupliquées par seed pour garder des comptes d'épisodes comparables.

## Commandes

Depuis `/tmp/opencode/lp_agents/evaluation` :

```bash
# Tests unitaires
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_eval_selected.py -q

# Smoke test : 1 token, 1 seed, folds journaliers, 6 politiques
/home/legrandmonarqque/mg2/bin/python scripts/evaluate_selected.py \
  --checkpoint models/grand_generaliste.pt \
  --limit 1 --seeds 1 --segment-days 1 \
  --out runs_agent/smoke.json --markdown runs_agent/smoke.md

# Test limité 3 tokens / 3 seeds / folds de 5 jours (mode conservateur)
/home/legrandmonarqque/mg2/bin/python scripts/evaluate_selected.py \
  --checkpoint models/grand_generaliste.pt \
  --limit 3 --seeds 3 --segment-days 5 \
  --out runs_agent/eval_test_limit3_tvlcap.json \
  --markdown runs_agent/eval_test_limit3_tvlcap.md \
  --csv runs_agent/eval_test_limit3_tvlcap.csv

# Même run avec le modèle de frais historique (borne haute)
/home/legrandmonarqque/mg2/bin/python scripts/evaluate_selected.py \
  --checkpoint models/grand_generaliste.pt \
  --limit 3 --seeds 3 --segment-days 5 --fee-mode range \
  --out runs_agent/eval_test_limit3.json \
  --markdown runs_agent/eval_test_limit3.md

# Rapport Markdown/CSV depuis un JSON déjà produit
/home/legrandmonarqque/mg2/bin/python scripts/eval_report.py \
  runs_agent/eval_test_limit3_tvlcap.json \
  --out runs_agent/report_check.md --csv runs_agent/report_check.csv

# Comparaison de deux rapports
/home/legrandmonarqque/mg2/bin/python scripts/eval_report.py \
  runs_agent/eval_test_limit3_tvlcap.json runs_agent/eval_test_limit3.json \
  --out runs_agent/compare.md

# Évaluation complète du split test (34 tokens), non exécutée ici
/home/legrandmonarqque/mg2/bin/python scripts/evaluate_selected.py \
  --checkpoint models/grand_generaliste.pt \
  --seeds 3 --segment-days 5 \
  --out runs_agent/eval_full_test.json
```

Options utiles :

- `--policies transformer,fixed_range_20pct` pour restreindre ;
- `--policy-mode argmax` ou `both` ;
- `--capital-sol`, `--gas-sol`, `--priority-micro` ;
- `--fee-mode tvl_cap|range|perbin` ;
- `--no-recenter-bins`, `--synthetic-bg` ;
- `--split val` pour valider, `--split train` uniquement pour diagnostiquer
  (jamais pour conclure).

## Tests

```text
$ /home/legrandmonarqque/mg2/bin/python -m pytest tests/test_eval_selected.py -q
.................                                                        [100%]
17 passed in ~1.5s
```

Couverture :

- découpage walk-forward (`split_segments`) ;
- drawdown, temps sous l'eau, temps de breakeven ;
- décomposition exacte frais/coûts/IL ;
- agrégats médiane/moyenne/% profitable/% négatif/percentiles ;
- poids égal par pool ;
- baselines analytiques HODL/no-trade ;
- plafond de part de frais TVL ;
- recentrage des bins ;
- sélection stricte du split et `--limit` ;
- sanitisation JSON (NaN → null) ;
- échantillonnage/argmax des actions ;
- construction d'un env réel synthétique et boucle `run_episode` ;
- rendu Markdown + CSV.

## Résultats du test limité

Commande : `--checkpoint models/grand_generaliste.pt --limit 3 --seeds 3
--segment-days 5`. Tokens évalués : `ANTHROPIC` (3,4 j, 1 fold),
`ANTHROPIC` (30 j, 6 folds), `baton` (30 j, 6 folds). 39 épisodes par
politique, 234 au total. Runtime ≈ 67–69 s sur GPU.

### Mode `tvl_cap` (conservateur, défaut)

| Politique | PnL méd. | PnL moy. | % prof. | % négatif | Excès méd. | % > HODL | Frais méd. | Coûts méd. | IL méd. | Repos méd. | Max DD méd. | Sous l'eau | % BE | Temps BE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer (sample) | -8,33 % | -11,79 % | 10,3 % | 89,7 % | -6,83 % | 25,6 % | +9,03 % | +5,57 % | +5,98 % | 245 | 20,7 % | 99,2 % | 89,7 % | 1,08 h |
| HODL 100 % token | -13,38 % | -8,28 % | 23,1 % | 69,2 % | -6,69 % | 23,1 % | 0 | 0 | — | 0 | 21,7 % | 98,5 % | 100 % | 0,92 h |
| No-trade 50/50 | -6,69 % | -4,14 % | 23,1 % | 69,2 % | 0,00 % | 0 % | 0 | 0 | 0 | 0 | 11,9 % | 98,5 % | 100 % | 0,92 h |
| Fixed range 20 % | -4,79 % | -5,03 % | 38,5 % | 61,5 % | -2,93 % | 46,2 % | +9,42 % | +4,80 % | +6,47 % | 1 | 17,0 % | 95,4 % | 76,9 % | 0,75 h |
| Periodic 1h | -4,57 % | -6,45 % | 23,1 % | 76,9 % | -4,02 % | 23,1 % | +0,61 % | +4,83 % | -0,03 % | 28 | 10,3 % | 99,7 % | 46,2 % | 0,62 h |
| Random | -10,87 % | -8,19 % | 17,9 % | 82,1 % | -7,32 % | 20,5 % | +5,18 % | +6,86 % | +3,25 % | 413 | 19,0 % | 99,6 % | 61,5 % | 2,62 h |

Lecture :

- les colonnes frais/coûts/IL sont des médianes par métrique : elles ne
  s'additionnent pas exactement à la médiane de l'excès, même si la
  décomposition est exacte épisode par épisode ;
- dans l'hypothèse conservatrice, le modèle **perd** face au no-trade et à
  fixed range 20 % sur cet échantillon ;
- il sur-trade (245 repositions médianes) : frais +9 %, coûts +5,6 %,
  IL +6 %, pour un excès médian de -6,8 % ;
- le drawdown médian (20,7 %) est proche de HODL token (21,7 %) et supérieur
  au no-trade (11,9 %) ;
- fixed range 20 % est la meilleure baseline (PnL médian -4,79 %, 38,5 % de
  folds profitables), mais reste négative à cause du biais post-ATH.

### Mode `range` (historique, borne haute)

| Politique | PnL méd. | PnL moy. | % prof. | % négatif | Excès méd. | % > HODL | Frais méd. | Coûts méd. | IL méd. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer (sample) | +30,95 % | +134,15 % | 94,9 % | 5,1 % | +35,50 % | 94,9 % | +51,73 % | +5,62 % | +8,85 % |
| Fixed range 20 % | +33,23 % | +31,44 % | 76,9 % | 23,1 % | +35,10 % | 84,6 % | +42,51 % | +4,80 % | +6,47 % |
| Periodic 1h | +1,90 % | +23,41 % | 53,8 % | 46,2 % | +10,89 % | 53,8 % | +3,90 % | +4,83 % | -0,03 % |
| Random | +9,96 % | +38,95 % | 69,2 % | 30,8 % | +12,62 % | 71,8 % | +30,00 % | +6,97 % | +3,34 % |

Le token `baton` illustre le problème : le modèle y a un excès médian de
**+173,9 %** et des frais médians de **+208,3 %** en 5 jours. C'est un artefact
du snapshot statique : la part de l'agent dans son range est surestimée, car
les autres LP ne sont pas simulés en train de combler les trous. Ce mode est
conservé pour reproduire/comparer l'ancien benchmark, pas pour conclure.

### Walk-forward (mode `tvl_cap`)

| Fold | Période | Tokens | Transformer excès méd. / % prof. | Fixed range excès méd. / % prof. |
|---:|---|---:|---:|---:|
| 0 | J+0 → J+5 | 3 | -8,43 % / 11 % | -6,84 % / 33 % |
| 1 | J+5 → J+10 | 2 | -3,08 % / 0 % | +11,12 % / 50 % |
| 2 | J+10 → J+15 | 2 | -5,10 % / 0 % | -4,93 % / 0 % |
| 3 | J+15 → J+20 | 2 | -13,58 % / 0 % | -9,17 % / 0 % |
| 4 | J+20 → J+25 | 2 | -19,92 % / 17 % | -2,40 % / 100 % |
| 5 | J+25 → J+30 | 2 | -2,15 % / 33 % | +4,37 % / 50 % |

Le signe et l'ampleur changent fortement d'un fold à l'autre : c'est
exactement ce que le benchmark 7 jours unique ne montrait pas.

### Agrégats par pool (modèle, `tvl_cap`)

| Token | Jours | Folds | Excès méd. | % prof. | Frais méd. | Max DD méd. |
|---|---:|---:|---:|---:|---:|---:|
| ANTHROPIC (Bnoev1) | 3,4 | 1 | -12,17 % | 0 % | +1,59 % | 21,9 % |
| ANTHROPIC (EZyszD) | 30,0 | 6 | -5,24 % | 16,7 % | +4,14 % | 12,7 % |
| baton | 30,0 | 6 | -9,65 % | 5,6 % | +13,43 % | 23,9 % |

Le modèle ne bat aucune des trois pools en médiane. L'échantillon est trop
petit pour une conclusion statistique ; il sert de smoke test du harness.

### Argmax

`--policy-mode argmax` produit des actions dégénérées sur le checkpoint testé
(politique type « keep »), donc un excès exactement nul vs no-trade. C'est
attendu : `evaluate.py` documente déjà que l'argmax peut être dégénéré si les
probabilités sont plates. Utiliser `sample` pour l'évaluation principale.

## Limites

1. **Échantillon limité** : le test complet 34 tokens n'a pas été lancé ici
   (temps). Les 3 tokens/39 épisodes ne permettent pas de conclure sur le
   modèle ; ils valident le harness.
2. **Biais post-ATH** : toutes les fenêtres commencent après l'ATH. Les PnL
   absolus sont négatifs par construction sur beaucoup de tokens ; comparer
   les politiques entre elles, pas à une performance attendue.
3. **Liquidité statique** : un seul snapshot on-chain par token, recentré au
   début de chaque fold. Pas d'historique des BinArray, pas de nouveaux LP,
   pas de fermeture de positions concurrentes. C'est la limite la plus
   importante.
4. **Frais** : `tvl_cap` est une borne conservatrice ; `range` est une borne
   haute qui peut surestimer les frais d'un facteur 10 à 100. Aucun carnet
   d'ordres, MEV, slippage, transaction échouée ni priority fee dynamique.
5. **Folds indépendants** : capital réinitialisé, pas de compounding, pas de
   position transportée. Une position ouverte en fin de fold est valorisée
   mais fermée implicitement au fold suivant.
6. **Largeur plafonnée à 70 bins** : les largeurs 20 % sont tronquées pour les
   bin_step faibles (1, 2, 4, 5). Le baseline fixed range 20 % peut donc être
   effectivement plus étroit ; `effective_width_pct` le documente.
7. **Gas** : défaut 0.3 SOL (au lieu de 0.2 du checkpoint) pour rendre la
   baseline 20 % réalisable. Le modèle est donc légèrement hors distribution ;
   `--gas-sol 0.2` reproduit le réglage d'entraînement, au prix d'une baseline
   parfois impossible à ouvrir.
8. **Pas d'inférence statistique** : médianes, moyennes trimmées et
   percentiles sont descriptifs ; pas de bootstrap ni de test apparié.
9. **Tokens benchmark** : les 10 tokens exclus du train sont dans le split
   test. C'est voulu (évaluation hors train), mais il faut le garder en tête
   pour l'interprétation.

## Intégration

- Aucun changement dans `meteora_lp/`, `scripts/evaluate.py`,
  `scripts/benchmark_top_tokens.py` ou les datasets.
- `scripts/evaluate_selected.py` réutilise :
  - `scripts/evaluate.py::load_model` ;
  - `scripts/benchmark_top_tokens.py` pour `path_from`, `rebalance_bins`,
    `fee_for_bar`, `per_bin_fee_for_bar`, `position_price_bounds`,
    `SOL_PRICE` ;
  - `scripts/replay_meanfield.py::PoolLiquidity` ;
  - `meteora_lp.baselines`, `meteora_lp.env`, `meteora_lp.ppo`.
- `scripts/eval_report.py` ne dépend d'aucun modèle : il peut rendre n'importe
  quel JSON conforme et servir en CI.
- Pour le coordinateur : lancer l'évaluation complète avec la commande
  ci-dessus, puis intégrer `runs_agent/eval_full_test.json` et son Markdown
  dans le rapport final. Les champs `overall`, `overall_equal_token`,
  `by_pool`, `by_segment` et `episodes` sont stables et documentés dans le
  JSON (`meta`).
- Prochaines étapes recommandées : remplacer le snapshot statique par des
  snapshots historiques de BinArray, ajouter un modèle d'exécution
  (slippage/échecs/priority fee dynamique), et calculer des intervalles de
  confiance par bootstrap sur les pools.
