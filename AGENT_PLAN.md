# Plan de coordination multi-agents

Objectif : accelerer le projet sans casser la codebase. Chaque agent travaille dans
une copie isolee et rend un rapport. Le coordinateur integre ensuite les modules.

## Regles generales

- Python : `/home/legrandmonarqque/mg2/bin/python`
- Ne jamais modifier `runs/`, `models/`, `vendor/` : ils sont en lecture seule via symlink.
- Ecrire les sorties dans `runs_agent/` dans la copie de l'agent.
- Ne pas toucher aux processus de build en cours (`runs/selected_dataset`, `runs/synthetic_30gb`).
- Ne pas modifier les fichiers hors de son perimetre.
- Ajouter des tests et les executer.
- Ecrire `AGENT_REPORT.md` : fichiers, tests, resultats, limites, integration.
- Si une integration dans le coeur est necessaire, fournir un patch ou des instructions
  precises dans `INTEGRATION.md`, sans editer le fichier coeur si possible.

## Workspaces

Chaque agent a une copie dans `/tmp/opencode/lp_agents/<agent>/` avec :
`meteora_lp/`, `scripts/`, `tests/`, `pyproject.toml`, et des symlinks vers
`runs/`, `models/`, `vendor/`.

## Agents

### 1. indexer_source
Perimetre : `meteora_lp/indexer/source.py`, `scripts/indexer/source_signatures.py`, tests.
But : filtrer SolArchive / BigQuery sur le programme DLMM et les 115 pools, produire
les signatures concernees. Gerer les partitions par jour, le cache, les colonnes
minimales. Ne pas decoder les instructions. Documenter les limites du schema SolArchive.

### 2. indexer_rpc
Perimetre : `meteora_lp/indexer/rpc.py`, `scripts/indexer/fetch_transactions.py`, tests.
But : recuperer les transactions completes par signature via RPC Solana, avec cache,
retry, rate-limit, concurrence, JSONL/Parquet. Gerer les transactions versionnees.

### 3. indexer_decode
Perimetre : `meteora_lp/indexer/decode.py`, `scripts/indexer/decode_transactions.py`, tests.
But : decoder les instructions DLMM avec `vendor/dlmm-sdk/idls/dlmm.json`.
Extraire swaps, add/remove liquidity, claims, positions, bin arrays. Gerer les
instructions internes et les logs Anchor. Produire un schema normalise.

### 4. indexer_state
Perimetre : `meteora_lp/indexer/reconstruct.py`, `aggregate.py`, tests.
But : reconstruire l'etat des bins a partir de l'etat initial + evenements, puis
agreger en 5 min : `pool_state_5m`, `bin_state_5m`, `liquidity_events`, `positions`.
Valider les invariants et documenter les hypotheses.

### 5. reward
Perimetre : `meteora_lp/env.py`, `meteora_lp/hard_env.py`, `meteora_lp/ppo.py`,
`scripts/train_general.py`, tests.
But : ajouter des modes de reward alignes sur le PnL reel vs HODL, avec suivi
cumulatif frais - couts - IL, drawdown, penalite de negativite, stop-loss/action gate.
Garder les modes existants par defaut. Tests et ablations documentees.

### 6. features
Perimetre : `meteora_lp/features_v2.py`, `scripts/features_v2_preview.py`, tests.
But : implementer les features manquantes : momentum signe, drawdown, TVL, turnover,
fee yield, concentration des bins, cout d'entree, regime, PnL cumule. Ne pas modifier
le modele ; fournir les instructions d'integration.

### 7. predictive
Perimetre : `meteora_lp/predictive.py`, `scripts/train_predictive.py`, tests.
But : tete auxiliaire / modele de prevision du volume futur, volatilite et fee yield
par bin. Definir les labels, la loss, l'evaluation. Ne pas modifier le modele coeur ;
fournir les instructions d'integration.

### 8. actions
Perimetre : `meteora_lp/actions_v2.py`, `scripts/actions_v2_demo.py`, tests.
But : espace d'action plus fin : largeurs 1 bin / 0.5% / 1% / 2% / 5%, retrait partiel,
multi-position. Implementer les fonctions pures et la validation ; documenter
l'integration dans `env.py`.

### 9. execution
Perimetre : `meteora_lp/execution.py`, `scripts/execution_sim.py`, tests.
But : modeliser l'execution reelle : priority fee, slippage, transactions echouees,
claim/compound, rent, latence. Ne pas modifier `env.py` ; fournir les hooks.

### 10. evaluation
Perimetre : `scripts/evaluate_selected.py`, `scripts/eval_report.py`, tests.
But : evaluation walk-forward sur le split test de `runs/selected_dataset` :
3 seeds, mediane/moyenne, drawdown, % episodes negatifs, frais/IL, baselines.
Utiliser les checkpoints existants et le dataset reel.

## Ordre d'integration recommande

1. indexer_decode + indexer_state (coeur data exact)
2. indexer_source + indexer_rpc (acquisition)
3. reward + features
4. predictive + actions
5. execution
6. evaluation

## Non-objectifs

- Pas de refonte complete du modele.
- Pas de modification des datasets en cours.
- Pas de trading reel.
- Pas de promesses de rendement.
