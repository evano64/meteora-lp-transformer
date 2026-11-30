# Rapport agent `reward`

Objectif : aligner la recompense sur le PnL reel vs HODL, suivre le net cumule
`frais - couts - IL`, penaliser la negativite / le drawdown et ajouter un stop-loss
qui bloque les ouvertures et force la sortie quand le net cumule casse un seuil.

Tout le comportement historique est conserve par defaut : `reward_mode="hedged"`,
penalites nulles, gate desactive. Verification forte : sur deux rollouts deterministes
(env de base et `HardTokenEnv`), les recompenses sont **bit a bit identiques** a la
version d'origine du projet.

## 0. Resume

- `reward_mode` : `hedged` (defaut, inchange), `pnl` (variation de `D` vs HODL),
  `breakeven` (variation du net cumule `frais - couts - IL`).
- Suivi cumulatif expose dans `info` : `cum_fees_*`, `cum_costs_*`, `cum_il_*`,
  `cum_net_*`, `cum_pnl_pct`, `peak_net_pct`, `drawdown_pct`, `max_drawdown_pct`,
  `negative_steps`, `time_to_breakeven`, `breakeven_hit`.
- Penalites incrementales : `negative_penalty`, `drawdown_penalty`,
  `terminal_penalty`, plus `breakeven_bonus`.
- Stop-loss `breakeven_gate` : bloque ouvertures/repositions et force le withdraw
  (ou le keep) sous `gate_threshold_pct`.
- Logs PPO enrichis : net, frais, couts, IL, drawdown, pas negatifs, gate, breakeven.
- Tests : `tests/test_reward_modes.py` (19 tests), suite complete 74 tests OK.

Configuration recommandée pour l'objectif « ne pas laisser le net cumule devenir
negatif » (a calibrer, seuil -8 sur le hard dataset) :

```bash
python scripts/train_general.py --dataset runs/general_dataset \
  --reward-mode breakeven --negative-penalty 0.5 --drawdown-penalty 0.25 \
  --terminal-penalty 1.0 --breakeven-bonus 0.5 \
  --breakeven-gate --gate-threshold-pct -8 --gate-action withdraw \
  --out runs_agent/lp_breakeven_v1
```

---

## 1. Formules

### 1.1 Notations (lamports, sauf mention)

- `h0 = x0 * p0 + y0 + gas0` : capital initial, frais de gas inclus.
- `E_t = wallet_x * p_t + wallet_y + gas_t + rent_locked_t + valeur_position_t + frais_pendants_t`
  : valeur de l'agent au prix exterieur `p_t`.
- `HODL_t = x0 * p_t + y0 + gas0`.
- `D_t = (E_t - HODL_t) / h0` : PnL vs HODL (fraction).
- `tokens_{t-1} = wallet_x + position_x + frais_pendants_x` a la decision precedente.

### 1.2 Piste couverte (hedged)

```text
hedged_t = 100 * (E_t - E_{t-1} - tokens_{t-1} * (p_t - p_{t-1})) / h0
```

C'est exactement la formule historique. Elle isole la technique de LP de l'exposition
directionnelle des tokens deja detenus.

### 1.3 Piste PnL vs HODL

```text
pnl_t = 100 * (D_t - D_{t-1}) = 100 * (E_t - E_{t-1} - x0 * (p_t - p_{t-1})) / h0
```

La somme des `pnl_t` telescope exactement vers `100 * D_T` en fin d'episode.

### 1.4 Frais, couts, IL, net cumule

Flux en lamports :

```text
flux_frais_t  = (earned_x_t - earned_x_{t-1}) * p_t + (earned_y_t - earned_y_{t-1})
flux_couts_t  = max(0, (gas + rent_locked)_{t-1} - (gas + rent_locked)_t)
flux_hedged_t = E_t - E_{t-1} - tokens_{t-1} * (p_t - p_{t-1})
```

`earned_x/y` incluent les frais reclames, pendants et externes (`HardTokenEnv`). Les
frais sont valorises au prix de la decision ou ils sont captures.

`flux_couts_t` capture les frais de transaction et les loyers de `BinArray`
irrecoverables. Le loyer de position est remboursable : il s'annule dans
`gas + rent_locked`.

Cumuls (lamports) :

```text
cum_fees  += flux_frais_t
cum_costs += flux_couts_t
cum_net   += flux_hedged_t
cum_il     = cum_fees - cum_costs - cum_net
```

Les pourcentages exposes dans `info` sont :

```text
cum_fees_pct  = 100 * cum_fees  / h0
cum_costs_pct = 100 * cum_costs / h0
cum_il_pct    = 100 * cum_il    / h0
cum_net_pct   = 100 * cum_net   / h0
```

Identite comptable, exacte par construction :

```text
cum_net_pct = cum_fees_pct - cum_costs_pct - cum_il_pct
```

`cum_il` est le cout d'arbitrage / LVR + slippage + arrondis + toute revaluation non
capturee par les deux autres pistes. Il est **positif quand c'est une perte** et peut
etre negatif (gain de market making). C'est un residu assume : il garantit que le net
cumule est exactement le PnL couvert cumule, sans double comptage.

`cum_pnl_pct = 100 * D_t` reste expose separement (PnL vs HODL).

### 1.5 Recompense par mode

| `reward_mode` | `base_t` |
|---|---|
| `hedged` (defaut) | `hedged_t` |
| `pnl` | `pnl_t` |
| `breakeven` | `hedged_t` si `breakeven_basis="net"`, sinon `pnl_t` |

Puis, dans **tous** les modes, si les parametres sont non nuls :

```text
neg_depth_t = max(0, -N_t)                 # N_t = cum_net_pct (basis=net)
neg_inc_t   = max(0, neg_depth_t - neg_depth_{t-1})
peak_t      = max(peak_{t-1}, N_t)          # peak_0 = 0
dd_t        = max(0, peak_t - N_t)
dd_inc_t    = max(0, dd_t - dd_{t-1})

r_t = base_t
      - negative_penalty * neg_inc_t
      - drawdown_penalty * dd_inc_t
      + breakeven_bonus * 1[premier retour a N >= 0 apres une excursion negative]
      - terminal_penalty * neg_depth_t * 1[t == T]
```

- `N_t = 100 * D_t` si `breakeven_basis="pnl"`.
- Les penalites sont **incrementales** : chaque nouveau point de profondeur ou de
  drawdown est facture une seule fois. Le total est borne par `lambda` fois la somme
  des nouveaux plus-bas (et non par le nombre de pas) ; sur une trajectoire monotone,
  cela vaut `lambda * profondeur_max`. C'est important pour PPO : une penalite absolue
  par pas peut dominer les rendements sur 288 decisions.
- `breakeven_bonus` ne se declenche qu'une fois par episode, et seulement apres que
  le net soit passe sous zero (`breakeven_hit=True`).
- `time_to_breakeven` = index de decision (1..T) du premier retour a `N >= -1e-9`
  apres une excursion negative, sinon `-1`. Un episode qui n'est jamais negatif
  renvoie `-1`.
- `negative_steps` = nombre de decisions avec `N_t < -1e-9`. La tolerance
  `SIGN_EPS_PCT = 1e-9` evite qu'un hold pur (residu flottant ~1e-16) soit compte
  comme negatif.

### 1.6 Gate / stop-loss

Etat calcule apres chaque pas :

```text
gated_t = breakeven_gate and N_t < gate_threshold_pct - 1e-9
```

Au pas suivant, avant `_apply_action` :

| Etat | Action demandee | Action effective |
|---|---|---|
| gate actif, position ouverte, `gate_action="withdraw"` | n'importe laquelle | `withdraw` force (meme sur `keep`) |
| gate actif, position ouverte, `gate_action="keep"` | `reposition` | `keep` |
| gate actif, pas de position | `reposition` | `keep` (ouverture bloquee) |
| gate actif, pas de position | `keep` / `withdraw` | inchangee |

`info["gated"]` est l'etat utilise pour l'action du pas ; `info["gate_blocked"]`
indique que l'action a ete remplacee. Le seuil est en points de % de `h0`.

Une fois le gate declenche, il reste actif tant que le net ne remonte pas au-dessus
du seuil. Sans position, le net ne bouge quasiment plus (hors frais externes), donc
le gate est en pratique un arret definitif pour l'episode : c'est le comportement
« arret/withdraw si ca casse » demande.

---

## 2. Fichiers modifies

### `meteora_lp/env.py`

- `EnvConfig` : nouveaux champs (tous optionnels, defauts compatibles) :
  `reward_mode`, `breakeven_basis`, `negative_penalty`, `drawdown_penalty`,
  `terminal_penalty`, `breakeven_bonus`, `breakeven_gate`, `gate_threshold_pct`,
  `gate_action`. Validation dans `__post_init__` (`ValueError` si mode/basis/action
  inconnu ou penalite negative).
- Constantes : `KEEP`, `REPOSITION`, `WITHDRAW`, `REWARD_MODES`, `BREAKEVEN_BASES`,
  `GATE_ACTIONS`, `SIGN_EPS_PCT`.
- `LPEnv` : etat cumulatif (`cum_fees`, `cum_costs`, `cum_il`, `cum_net`, `peak_net`,
  `drawdown`, `max_drawdown`, `negative_steps`, `time_to_breakeven`, `breakeven_hit`,
  `gated`), remis a zero dans `_reset_reward_state()`.
- `_measure()` : calcule les flux de frais et de couts de l'intervalle
  (`_fees_flow`, `_costs_flow`) et expose `costs_interval_sol`.
- `_settle_reward()` : met a jour les cumuls, le drawdown, le bonus et calcule la
  recompense du mode. Utilise par `LPEnv.step` et `HardTokenEnv.step`.
- `_gate_action()` : applique le stop-loss.
- `_basis_pct()`, `_reward_info()` : selection de la piste (`net` / `pnl`) et
  metriques exposees.
- `info` : nouveaux champs
  `cum_fees_sol`, `cum_costs_sol`, `cum_il_sol`, `cum_net_sol`,
  `cum_fees_pct`, `cum_costs_pct`, `cum_il_pct`, `cum_net_pct`, `cum_pnl_pct`,
  `peak_net_pct`, `drawdown_pct`, `max_drawdown_pct`, `negative_steps`,
  `time_to_breakeven`, `breakeven_hit`, `gated`, `gate_blocked`, `gate_active`,
  `action_type`, `requested_action_type`, `reward_base`, `reward_hedged`,
  `reward_pnl`, `penalty_negative`, `penalty_drawdown`, `penalty_terminal`,
  `breakeven_bonus`.

### `meteora_lp/hard_env.py`

- `step()` utilise desormais `_settle_reward()` (au lieu de dupliquer la formule
  hedged) et applique le gate apres le masque `chute`.
- Le masque chute reste prioritaire : une action `reposition` hors chute est
  transformee en `keep`, puis le gate s'applique.

### `meteora_lp/ppo.py`

- `collect_rollouts()` collecte en fin d'episode : `final_net`, `final_pnl`,
  `final_fees`, `final_costs`, `final_il`, `max_drawdown`, `negative_steps`,
  `gated_steps`, `time_to_breakeven`, `breakeven_hit`.
- `train()` journalise dans `log.jsonl` :
  `reward_mode`, `net_pct_mean`, `net_pct_median`, `fees_pct_mean`,
  `costs_pct_mean`, `il_pct_mean`, `max_drawdown_pct_mean`,
  `negative_step_frac_mean`, `gated_frac_mean`, `breakeven_hit_rate`,
  `time_to_breakeven_mean`.
- `status.json` : `reward_mode`, `best_net_pct_median` (en plus des champs existants).
- `repositions_mean` compte desormais l'action **effective** (`info["action_type"]`) :
  un withdraw force par le gate n'est plus compte comme un reposition.
- Les cles historiques (`hedged_return_mean`, `pnl_pct_mean`, `pnl_pct_median`,
  `per_token`) sont conservees pour le dashboard.

### `scripts/train_general.py`

- Nouveaux arguments CLI : `--reward-mode`, `--breakeven-basis`,
  `--negative-penalty`, `--drawdown-penalty`, `--terminal-penalty`,
  `--breakeven-bonus`, `--breakeven-gate`, `--gate-threshold-pct`, `--gate-action`.
- Defauts : `hedged`, penalites 0, gate desactive (comportement inchange).

### `tests/test_reward_modes.py` (nouveau)

19 tests unitaires (voir section 4).

---

## 3. Hyperparametres

Tous les pourcentages sont en points de % du capital initial `h0`
(une valeur de 1.0 = 1 % du capital). Les penalites sont facturees par nouveau
point de profondeur/drawdown, pas par pas.

| Champ | Defaut | Role | Valeurs recommandees |
|---|---|---|---|
| `reward_mode` | `"hedged"` | base de recompense | `hedged` (compat), `pnl` (vs HODL), `breakeven` (objectif net) |
| `breakeven_basis` | `"net"` | piste du gate/penalites | `net` (frais - couts - IL), `pnl` (vs HODL) |
| `negative_penalty` | `0.0` | cout par nouveau point sous zero | 0.25 (doux), 0.5 (fort) |
| `drawdown_penalty` | `0.0` | cout par nouveau point de drawdown | 0.10 (doux), 0.25 (fort) |
| `terminal_penalty` | `0.0` | cout par point sous zero en fin d'episode | 0.5 (doux), 1.0 (fort) |
| `breakeven_bonus` | `0.0` | bonus unique au premier retour a zero | 0.25 a 0.5 |
| `breakeven_gate` | `False` | active le stop-loss | `True` pour l'objectif capital |
| `gate_threshold_pct` | `-5.0` | seuil de declenchement | -3 a -5 (pools stables), -8 a -12 (hard/volatil) |
| `gate_action` | `"withdraw"` | sortie forcee ou simple blocage | `withdraw` (protection), `keep` (pas de cout de sortie) |

Recommandations par usage :

| Usage | Commande (resume) |
|---|---|
| Baseline compatible | `--reward-mode hedged` |
| PnL vs HODL pur | `--reward-mode pnl` |
| Breakeven doux (shaping seul) | `--reward-mode breakeven --negative-penalty 0.25 --drawdown-penalty 0.1 --terminal-penalty 0.5 --breakeven-bonus 0.25` |
| Breakeven + stop-loss | ajouter `--breakeven-gate --gate-threshold-pct -5 --gate-action withdraw` |
| Hard tokens | seuil -8 a -12, `--terminal-penalty 1.0`, `--negative-penalty 0.5` |

Remarques de calibrage :

- `train_general.py` affiche un avertissement si `--reward-mode breakeven` est choisi
  sans aucune penalite et sans gate : dans ce cas le mode est exactement equivalent a
  `hedged` (basis `net`) ou `pnl` (basis `pnl`).
- `negative_penalty` et `drawdown_penalty` se recouvrent quand le net est sous zero
  et que le peak est a zero. C'est volontaire : un nouveau plus-bas sous zero coute
  les deux. Si vous ne voulez qu'une seule facture, mettez l'un des deux a 0.
- Le total des penalites est proportionnel aux nouveaux plus-bas, pas au nombre de
  pas : pas d'explosion sur les episodes longs.
- `reward_clip` (TrainConfig) s'applique par pas avant `reward_scale`. Une penalite
  terminale de -20 reste dans la borne par defaut de 50 ; si vous augmentez
  fortement `terminal_penalty`, verifiez `reward_clip`.
- Le seuil du gate doit etre calibre sur la distribution de `net_pct` du baseline
  sur le split de validation : un seuil trop proche de 0 declenche sur du bruit
  (un `SIGN_EPS_PCT=1e-9` protege uniquement le zero exact).

---

## 4. Tests

Commandes executees (le venv `mg2` n'a pas `pytest` ; on ajoute le site-packages
utilisateur qui le contient) :

```bash
PYTHONPATH=/home/legrandmonarqque/.local/lib/python3.12/site-packages \
  /home/legrandmonarqque/mg2/bin/python -m pytest tests/test_reward_modes.py -q
# 19 passed in ~1.5s

PYTHONPATH=/home/legrandmonarqque/.local/lib/python3.12/site-packages \
  /home/legrandmonarqque/mg2/bin/python -m pytest tests -q
# 74 passed, 415 subtests passed in ~3.5s
```

Un `python -m compileall meteora_lp scripts` passe. Les sorties sont conservees dans
`runs_agent/reward_logs/`.

Contenu des tests :

1. Defauts : `hedged`, penalites 0, gate off ; `EnvConfig(**asdict(cfg))` valide
   (rechargement de checkpoint).
2. Validation des modes/basis/gate/penalites invalides.
3. Mode `hedged` : recompense identique a la formule historique, identite
   `net = frais - couts - IL`, cumuls de frais/couts, `cum_pnl_pct`, JSON-serialisable,
   comptage des pas negatifs.
4. Hold pur : recompense nulle, net nul, pas de faux `negative_steps`.
5. `pnl` : recompense = `reward_pnl`, somme = `cum_pnl_pct`.
6. `breakeven` base `net` : recompense = `reward_hedged`.
7. `breakeven` base `pnl` : recompense = `reward_pnl`.
8. Selection de piste (`_basis_pct`).
9. Penalites : composantes exactes, incrementales, bornees par la profondeur max.
10. Penalite terminale seulement au dernier pas.
11. Bonus : un seul declenchement, `time_to_breakeven` correct, pas de second bonus.
12. Gate : withdraw force sur `reposition` et sur `keep`, blocage des reopenings,
    `gate_action="keep"`, gate desactive, seuil non atteint ; `action_type` /
    `requested_action_type` verifies.
13. `HardTokenEnv` : contrat de recompense partage (identite, composantes), couts de
    BinArray froids > 0, gate applique apres le masque chute.
14. `collect_rollouts` : nouvelles metriques presentes, shapes et valeurs finies.

Compatibilite verifiee manuellement : un rollout de 24 pas (env de base, seed 42,
actions fixes) et un rollout `HardTokenEnv` de 12 pas (seed 11, dataset
`runs/general_dataset`, chute forcee) donnent des listes de recompenses **identiques**
a l'ancienne implementation (`diff` vide), en mode `hedged` par defaut.

---

## 5. Logs PPO

Nouvelles cles par iteration dans `runs/.../log.jsonl` :

| Cle | Sens |
|---|---|
| `reward_mode` | mode actif |
| `net_pct_mean`, `net_pct_median` | net cumule final (frais - couts - IL), % de h0 |
| `fees_pct_mean` | frais captures cumules |
| `costs_pct_mean` | couts irrecoverables cumules |
| `il_pct_mean` | IL/LVR residuel cumule (positif = cout) |
| `max_drawdown_pct_mean` | drawdown max moyen depuis le peak (0 initial) |
| `negative_step_frac_mean` | fraction des decisions avec net < 0 |
| `gated_frac_mean` | fraction des decisions ou le gate etait actif |
| `breakeven_hit_rate` | fraction d'episodes revenus au-dessus de zero |
| `time_to_breakeven_mean` | temps moyen (decisions) de retour a zero, episodes concernes |

Les cles historiques restent presentes. `hedged_return_mean` est la somme des
recompenses du mode actif (pour le dashboard) ; en mode `breakeven` elle inclut donc
les penalites et le bonus.

---

## 6. Ablations a lancer

Toutes les sorties doivent aller dans `runs_agent/`. Utiliser 3 seeds (11, 12, 13)
et le meme budget d'iterations pour comparer. Le dataset general est en lecture seule
via `runs/general_dataset`.

### A. Mode de recompense

```bash
for mode in hedged pnl breakeven; do
  python scripts/train_general.py --dataset runs/general_dataset \
    --iterations 400 --n-envs 128 --n-workers 14 --seed 11 \
    --reward-mode "$mode" --out "runs_agent/abl_mode_$mode"
done
```

Comparer : `net_pct_median`, `pnl_pct_median`, `max_drawdown_pct_mean`,
`negative_step_frac_mean`, `breakeven_hit_rate`, `per_token`.

Note : l'arm `breakeven` sans shaping est un controle d'equivalence (il doit
reproduire `hedged` a l'identique) ; les effets propres au mode sont mesures en B/C.

### B. Intensite du shaping (sans gate)

```bash
# shaping doux
python scripts/train_general.py ... --reward-mode breakeven \
  --negative-penalty 0.25 --drawdown-penalty 0.10 --terminal-penalty 0.5 \
  --breakeven-bonus 0.25 --out runs_agent/abl_shape_soft
# shaping fort
python scripts/train_general.py ... --reward-mode breakeven \
  --negative-penalty 0.5 --drawdown-penalty 0.25 --terminal-penalty 1.0 \
  --breakeven-bonus 0.5 --out runs_agent/abl_shape_hard
```

But : verifier que le shaping reduit `negative_step_frac_mean` et
`max_drawdown_pct_mean` sans detruire `net_pct_median` ni `repositions_mean`.

### C. Seuil du gate

```bash
for thr in -3 -5 -8 -12; do
  python scripts/train_general.py ... --reward-mode breakeven \
    --negative-penalty 0.5 --drawdown-penalty 0.25 --terminal-penalty 1.0 \
    --breakeven-bonus 0.5 --breakeven-gate --gate-threshold-pct "$thr" \
    --gate-action withdraw --out "runs_agent/abl_gate_${thr}"
done
```

Comparer : `gated_frac_mean` (doit rester < ~0.3), net final, `negative_step_frac_mean`,
`repositions_mean`. Tester aussi `--gate-action keep` pour mesurer le cout des sorties
forcees.

### D. Piste du gate (net vs pnl)

```bash
python scripts/train_general.py ... --reward-mode breakeven \
  --breakeven-basis pnl --breakeven-gate --gate-threshold-pct -5 \
  --out runs_agent/abl_gate_pnl_basis
```

But : verifier si le stop-loss doit proteger le PnL vs HODL (exposition directionnelle)
ou le net LP (frais - couts - IL). En marche baissiere, les deux divergent.

### E. Evaluation hors entrainement

Utiliser `scripts/evaluate.py` / `scripts/evaluate_selected.py` sur le split test,
avec 3 seeds. **Attention** : `evaluate.py` recharge `EnvConfig` depuis le checkpoint,
donc le gate forme est actif a l'evaluation. Pour separer l'effet politique de l'effet
stop-loss, evaluer deux variantes : gate actif (deploiement) et
`replace(env_cfg, breakeven_gate=False)` (politique seule). Rapport :
% d'episodes avec `D < 0`, mediane de `D`, drawdown, frais/IL.

---

## 7. Risques et limites

1. **Gate non observe par la politique.** `N_FEATURES` est inchange (compatibilite
   checkpoints), donc le reseau ne voit ni `cum_net_pct`, ni `drawdown_pct`, ni
   `gated`. Il peut seulement inferer l'etat via `has_position` et `last_action`.
   Pour une politique optimale avec gate, ajouter ces trois features dans une version
   coordonnee (bump de `N_FEATURES`, re-entrainement). Ne pas le faire en meme temps
   que ce patch pour ne pas casser les checkpoints.
2. **Unites relatives a `h0`.** Le seuil et les penalites sont en % du capital
   *initial*, pas de l'equity courante. Apres une perte, le gate est relativement plus
   strict (meme seuil pour moins de capital) ; apres un gain, il est plus laxiste.
   C'est un choix de budget de risque fixe ; documenter les seuils en consequence.
3. **IL = residu.** `cum_il` est exact par construction, mais il melange LVR,
   slippage, arrondis et revaluation des frais. Ce n'est pas une attribution causale
   pure. Pour une decomposition plus fine, instrumenter les swaps par bin (agent
   execution/indexer) et remplacer le residu par un LVR explicite.
4. **Penalites incrementales uniquement.** Rester sous zero ne coute rien de plus
   apres le premier point. C'est voulu (bornage), mais si l'objectif est « revenir a
   zero vite », il faut une penalite de niveau (non fournie) ou augmenter le gate.
5. **Mode `pnl` = pari directionnel possible.** La politique peut choisir des ranges
   one-sided pour etre sous-exposee aux tokens avant une baisse. C'est aligne sur le
   PnL vs HODL, mais pas sur l'objectif « market neutral LP ». Utiliser `hedged` ou
   `breakeven` base `net` pour eviter cet incentif.
6. **Stop-loss dur.** Le withdraw force realise potentiellement la perte au pire
   moment et paie les couts de sortie. `gate_action="keep"` evite ce cout mais ne
   protege pas le capital. Le gate ne se relache que si le net remonte au-dessus du
   seuil ; sans position, cela n'arrive quasiment jamais (hors frais externes), donc
   l'episode est en pratique termine cote trading.
7. **Frais externes du hard env.** `MeanFieldFeeModel` ajoute des frais au wallet
   (`external_fee_y`). Ils sont comptes dans `cum_fees` : c'est correct economiquement
   (ce sont les frais LP du benchmark), mais `cum_net` n'est pas uniquement du PnL AMM.
8. **Penalite terminale et bootstrap PPO.** `collect_rollouts` bootstrap la valeur a
   l'horizon (`values[:, horizon]`). La penalite terminale est bien dans le reward du
   dernier pas, mais le bootstrap peut en attenuuer l'effet dans l'avantage. Si vous
   voulez un cout terminal strict, il faudra une variante de GAE sans bootstrap sur
   `done` (hors perimetre de ce patch).
9. **`time_to_breakeven` = premier retour seulement.** Si le net repasse negatif
   ensuite, le champ n'est pas mis a jour (le bonus non plus). C'est un indicateur de
   premiere recuperation, pas un temps total passe sous zero (voir `negative_steps`).
10. **Validation de configuration.** `EnvConfig.__post_init__` rejette les valeurs
    invalides ; les anciens checkpoints (champs absents) gardent les defauts. Les
    nouveaux checkpoints contiennent les champs ; `evaluate.py` les recharge tels
    quels.
11. **Bruit flottant.** `SIGN_EPS_PCT=1e-9` evite de compter un hold pur comme
    negatif. Ne pas mettre ce seuil a 0 : le PnL en delta produit des residus ~1e-15.
12. **Dashboard.** Les nouvelles metriques sont dans `log.jsonl` / `status.json` mais
    `scripts/dashboard.py` n'affiche que les anciennes. Une courbe
    `net_pct_median` + `max_drawdown_pct_mean` serait utile (petite modification a
    faire dans un patch ulterieur, hors perimetre).

---

## 8. Integration

- Aucun changement de `vec_env.py` : `EnvConfig` est transmis tel quel aux workers.
- `N_FEATURES` et l'espace d'action sont inchanges : les checkpoints existants
  restent chargeables, et le mode `hedged` par defaut reproduit exactement l'ancien
  comportement.
- `HardTokenEnv` et `LPEnv` partagent desormais `_settle_reward()` : une seule
  formule a maintenir.
- `scripts/evaluate.py` recharge `EnvConfig` depuis le checkpoint. Pour une
  evaluation « politique seule », remplacer le gate par `breakeven_gate=False` au
  chargement ; pour une evaluation « deploiement », garder la config.
- Les checkpoints contiennent maintenant les champs de reward ; les anciens
  checkpoints n'en contiennent pas et utilisent les defauts (`hedged`, penalites 0,
  gate off).
- Pour un entrainement breakeven recommande :

```bash
python scripts/train_general.py --dataset runs/general_dataset \
  --iterations 1000 --n-envs 128 --n-workers 14 --seed 11 \
  --reward-mode breakeven --negative-penalty 0.5 --drawdown-penalty 0.25 \
  --terminal-penalty 1.0 --breakeven-bonus 0.5 \
  --breakeven-gate --gate-threshold-pct -8 --gate-action withdraw \
  --out runs_agent/lp_breakeven_v1
```

  Commencer par le seuil -8 sur le hard dataset (les swings de net y sont plus
  grands) ; calibrer -3 a -5 sur les pools stables. Surveiller `gated_frac_mean`
  et `negative_step_frac_mean` dans `log.jsonl`.
