# Rapport agent `execution`

## 1. Resume

Couche d'execution independante pour les actions DLMM :

- `meteora_lp/execution.py` : configuration, couts de transaction, priority fee,
  loyers, slippage, latence, echecs, retries et simulateurs
  `open` / `reposition` / `withdraw` / `claim` / `compound`.
- `scripts/execution_sim.py` : simulation de couts sur un pool DLMM synthetique
  avec comparaison de scenarios de priority fee et de modes de frais.
- `tests/test_execution.py` : 62 tests sur les couts, le slippage, les echecs,
  les retries, claim/compound et les bornes.
- Aucun fichier coeur (`env.py`, `chain.py`, `dlmm/`) n'a ete modifie.

La suite complete du workspace passe : **117 tests, 415 subtests** (dont les 62
nouveaux).

## 2. Fichiers

| Fichier | Role |
|---|---|
| `meteora_lp/execution.py` | Module d'execution pur, sans reseau ni ecriture. |
| `scripts/execution_sim.py` | Simulation de couts et scenarios de priority fee. |
| `tests/test_execution.py` | Tests unitaires pytest. |
| `runs_agent/execution_sim.json` | Sortie par defaut (1 jour, mode claim). |
| `runs_agent/execution_sim_both.json` | Claim vs compound sur 1 jour. |
| `runs_agent/execution_sim_cold.json` | Pool sans liquidite concurrente (loyers BinArray). |
| `runs_agent/execution_sim_highfail.json` | Scenario a 80 % d'echec et retries. |

Aucune ecriture dans `runs/`, `models/` ou `vendor/` ; toutes les sorties sont
dans `runs_agent/`. Les fichiers coeur de la copie de l'agent (`env.py`,
`chain.py`, `dlmm/`) n'ont pas ete modifies. `chain.py`, `dlmm/pool.py` et
`dlmm/position.py` sont identiques a la copie principale ; `env.py` de la copie
principale a evolue pendant la tache (travail d'un autre agent), sans
modification de notre copie.

## 3. Modele d'execution

### 3.1 Frais de transaction

Pour une transaction :

```text
priority_lamports = ceil(CU_limite x prix_micro_lamports_par_CU / 1_000_000)
tx_fee_lamports   = signatures x 5_000 + priority_lamports
CU_limite         = ceil(CU_mesures x compute_unit_buffer)
```

`compute_unit_buffer >= 1` modelise une limite de compute units demandee
superieure aux CU reellement consommes (la priority fee est payee sur la limite).
La formule et les CU mesures sont identiques a `meteora_lp/chain.py`
(`FeeModel.tx_cost`).

Bundles par action (CU mesures on-chain) :

| Action | Transactions | CU | Signatures |
|---|---|---:|---:|
| `open` | initialize_position, add_liquidity_by_strategy | 271 863 | 2 |
| `open` + 1 BinArray | + initialize_bin_array | 483 731 | 3 |
| `reposition` | close (3 tx) + open (2 tx) | 550 456 | 5 |
| `withdraw` (close) | remove_liquidity, claim_fee, close_position | 278 593 | 3 |
| `withdraw` (partiel) | remove_liquidity | 189 086 | 1 |
| `claim` | claim_fee | 79 334 | 1 |
| `compound` | claim_fee, add_liquidity_by_strategy | 340 909 | 2 |

Exemple a 100 000 micro-lamports/CU (table generee par le module) :

| Action | TX fee | Priority | Signatures | Loyer paye | Loyer rendu | Loyer perdu | Slippage (20 SOL, 10 bps) | Cout economique |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| open | 37 187 | 27 187 | 10 000 | 57 406 080 | 0 | 0 | 20 000 000 | 20 037 187 |
| open + 2 BinArray | 89 561 | 69 561 | 20 000 | 200 280 960 | 0 | 142 874 880 | 20 000 000 | 162 964 441 |
| reposition | 80 048 | 55 048 | 25 000 | 57 406 080 | 57 406 080 | 0 | 20 000 000 | 20 080 048 |
| withdraw (close) | 42 861 | 27 861 | 15 000 | 0 | 57 406 080 | 0 | 0 | 42 861 |
| withdraw (partiel) | 23 909 | 18 909 | 5 000 | 0 | 0 | 0 | 0 | 23 909 |
| claim | 12 934 | 7 934 | 5 000 | 0 | 0 | 0 | 0 | 12 934 |
| compound | 44 092 | 34 092 | 10 000 | 0 | 0 | 0 | 20 000 000 | 20 044 092 |

### 3.2 Loyers

Les formules viennent de `chain.py` :

```text
POSITION_RENT   = (128 + 8_120) x 3_480 x 2 = 57 406 080 lamports
BIN_ARRAY_RENT  = (128 + 10_136) x 3_480 x 2 = 71 437 440 lamports
```

- Le loyer de position est **remboursable** a la fermeture. Il est immobilise a
  l'ouverture puis rendu au `withdraw`/`reposition`.
- Le loyer des BinArray crees est **irrecuperable**. Il est compte dans
  `sunken_rent_lamports` et dans le cout economique.
- `cost_lamports` exclut le loyer de position remboursable ; `cash_cost_lamports`
  donne l'impact net sur le budget d'execution (`tx_fee + rent_paid - refund`).
  A la fermeture, `cash_cost` peut etre negatif (remboursement net).

### 3.3 Slippage

Le slippage est une perte de valeur sur le notionnel de l'action, pas un impact
de prix AMM : un depot DLMM ne traverse pas de bins. Pour un depot, il represente
la derive de prix pendant la latence (depot a un prix devenu defavorable).

```text
bps_eff = bps_action + slippage_bps_per_second x latence_s + N(0, sigma)
si notionnel > 0 et bps_eff > max_slippage_bps : echec (tolerance depassee)
slippage_lamports = ceil(notionnel x max(bps_eff, 0) / 10_000)
```

Defauts par action :

| Action | Slippage de base |
|---|---|
| open, reposition | `slippage_bps` (10 bps) |
| compound | `compound_slippage_bps` ou `slippage_bps` |
| withdraw | `withdraw_slippage_bps` (0) |
| claim | `claim_slippage_bps` (0) |

Un retrait DLMM rend exactement les montants au prorata, et un claim rend
exactement les frais : 0 slippage par defaut est volontaire. Les surcharges
permettent de modeliser un swap ulterieur.

### 3.4 Echecs et retries

Chaque tentative :

1. tire une latence `N(latency_ms, jitter)` bornee par `max_latency_ms` ;
2. echoue avec `failure_probability` ;
3. sinon tire le slippage ; un depassement de `max_slippage_bps` est un echec ;
4. en cas de succes, applique loyers + slippage et s'arrete.

En cas d'echec :

- aucun changement d'etat (hypothese d'atomicite du bundle) ;
- les frais sont factures si `charge_fee_on_failure=True` (transaction incluse
  puis rejetee) ; sinon ils sont nuls (transaction droppee) ;
- retry jusqu'a `retry_attempts` (max 10), avec
  `priority = base x retry_priority_multiplier^tentative` (defaut 1,5) ;
- en cas d'echec definitif, `success=False`, `attempts=1+retry_attempts`,
  `failed_attempts=attempts`, aucun loyer ni slippage.

Probabilite d'echec globale pour des echecs independants :
`p^(1+retry_attempts)`. Avec `p=2 %` et 2 retries : `8e-6`.

### 3.5 Latence et timestamp

`ExecutionResult.timestamp` est l'instant de soumission fourni par l'appelant.
`latency_ms` est la somme des latences de toutes les tentatives.
`completion_timestamp = timestamp + latency_ms / 1000`.

### 3.6 Cout economique

```text
cost_lamports      = tx_fee_lamports + sunken_rent_lamports + slippage_lamports
cash_cost_lamports = tx_fee_lamports + rent_paid_lamports - rent_refunded_lamports
all_in_lamports    = cash_cost_lamports + slippage_lamports
```

`cost_lamports` est le cout economique de l'action (frais + loyers perdus +
slippage). `cash_cost_lamports` sert a mettre a jour un budget de gas : il inclut
le loyer de position immobilise, mais pas le slippage. `all_in_lamports` donne
l'impact cash complet, slippage inclus.

### 3.7 API

```python
from meteora_lp.execution import (
    ExecutionConfig, ExecutionAction, simulate_open, simulate_reposition,
    simulate_withdraw, simulate_claim, simulate_compound,
    position_notional_lamports,
)

cfg = ExecutionConfig(
    priority_micro_lamports_per_cu=100_000,
    slippage_bps=10,
    failure_probability=0.02,
    retry_attempts=2,
)

result = simulate_open(cfg, notional_lamports=20_000_000_000, new_bin_arrays=1, rng=42)
print(result.success, result.cost_lamports, result.slippage_bps)
```

`ExecutionConfig.from_env(env)` construit une config depuis `LPEnv` sans importer
`env.py` : il lit `env.fees.priority_micro_lamports_per_cu` et
`env.fees.signature_fee`. `ExecutionConfig.to_fee_model()` fait l'inverse et
retourne un `FeeModel` equivalent, utile pour garder `env.fees` aligne.

## 4. Script `scripts/execution_sim.py`

Le script simule un pool DLMM synthetique avec :

- une trajectoire GBM (+ sauts) par decision de 5 minutes ;
- une liquidite concurrente recentree toutes les heures ;
- des swaps retail et un arbitrage vers le prix externe ;
- une position de reference (largeur 2 % par defaut) ouverte, repositionnee
  toutes les 2 h, avec claim ou compound toutes les 6 h, puis fermee ;
- une replay des evenements pour chaque scenario de priority fee.

Les couts d'execution ne modifient pas l'etat du pool : le PnL brut et les frais
sont ceux du moteur, les couts sont deduits apres coup. Le meme seed est utilise
pour tous les scenarios ; seuls les prix de priority fee changent.

### 4.1 Commande par defaut (1 jour, mode claim)

```bash
cd /tmp/opencode/lp_agents/execution
/home/legrandmonarqque/mg2/bin/python scripts/execution_sim.py \
    --days 1 --out runs_agent/execution_sim.json
```

Resultat (`runs_agent/execution_sim.json`) :

```text
Pool bin100_base0.25_in (bin_step=100, base=0.250%) | 16 actions | 1184 swaps
Capital 20.00 SOL | repositions 11 | claims 3 | frais bruts +1.0342 SOL | LP vs HODL +0.7635 SOL
scenario         prio/CU   cout SOL      frais      slip     loyer  echecs  retries   net/HODL
p1000               1000   0.170791   0.000322  0.170469  0.000000       0        0   0.592711
p10000             10000   0.170853   0.000383  0.170469  0.000000       0        0   0.592650
p100000           100000   0.171468   0.000999  0.170469  0.000000       0        0   0.592034
p1000000         1000000   0.177628   0.007158  0.170469  0.000000       0        0   0.585875
p5000000         5000000   0.205001   0.034532  0.170469  0.000000       0        0   0.558501
```

Lecture :

- Les frais de transaction passent de 0,000322 a 0,034532 SOL (x107) entre
  1 000 et 5 000 000 micro-lamports/CU.
- Le cout total ne progresse que de +20 % car le slippage (0,1705 SOL, soit
  10 bps sur les depots/repositions, 8,9 bps effectifs sur 191,7 SOL de notionnel
  cumule) domine.
- A basse priority, les frais sont negligeables devant le slippage (99,8 % du
  cout a 1 000 micro-lamports/CU). A 5 M micro-lamports/CU, la priority devient
  ~17 % du cout total et le slippage encore 83 %.
- `LP vs HODL` est positif sur cette trajectoire synthetique ; ce n'est **pas**
  une performance attendue.

### 4.2 Claim vs compound

```bash
/home/legrandmonarqque/mg2/bin/python scripts/execution_sim.py \
    --days 1 --fee-mode both --out runs_agent/execution_sim_both.json
```

| Mode | Scenario | Cout SOL | Frais SOL | Slippage SOL | Net vs HODL SOL |
|---|---|---:|---:|---:|---:|
| claim | p1000 | 0.170791 | 0.000322 | 0.170469 | 0.592711 |
| claim | p100000 | 0.171468 | 0.000999 | 0.170469 | 0.592034 |
| claim | p5000000 | 0.205001 | 0.034532 | 0.170469 | 0.558501 |
| compound | p1000 | 0.170964 | 0.000338 | 0.170626 | 0.592565 |
| compound | p100000 | 0.171719 | 0.001093 | 0.170626 | 0.591810 |
| compound | p5000000 | 0.209097 | 0.038471 | 0.170626 | 0.554432 |

Le compound coute un peu plus cher par evenement (claim + add, 2 transactions)
et applique le slippage aux frais redeposes. Sur 1 jour et 3 compounds, l'ecart
de PnL brut avec le claim reste faible (~3e-5 SOL) car les frais redeposes sont
petits ; sur des horizons plus longs, le compound augmente le notionnel et les
frais futurs.

### 4.3 Pool froid : dominante des loyers BinArray

```bash
/home/legrandmonarqque/mg2/bin/python scripts/execution_sim.py \
    --days 0.25 --tvl-sol 0 --rebalance-minutes 60 \
    --priority-scenarios 1000,100000,5000000 \
    --out runs_agent/execution_sim_cold.json
```

```text
scenario         prio/CU   cout SOL      frais      slip     loyer  echecs  retries   net/HODL
p1000               1000   0.253444   0.000169  0.110400  0.142875       0        0   0.164638
p100000           100000   0.253821   0.000546  0.110400  0.142875       0        0   0.164261
p5000000         5000000   0.272469   0.019194  0.110400  0.142875       0        0   0.145613
```

Deux BinArray crees a l'ouverture coutent 0,142875 SOL (2 x 71 437 440
lamports), soit 56 % du cout a 1 000 micro-lamports/CU. Sur un pool froid, les
loyers irrecuperables dominent ; sur un pool avec liquidite existante, ils sont
souvent deja payes par les autres LP.

### 4.4 Echecs et retries

```bash
/home/legrandmonarqque/mg2/bin/python scripts/execution_sim.py \
    --days 0.5 --failure-prob 0.8 --retries 1 \
    --priority-scenarios 1000,5000000 \
    --out runs_agent/execution_sim_highfail.json
```

```text
scenario         prio/CU   cout SOL      frais      slip     loyer  echecs  retries   net/HODL
p1000               1000   0.028605   0.000267  0.028338  0.000000       5        6   0.125179
p5000000         5000000   0.062617   0.034279  0.028338  0.000000       5        6   0.091167
```

Avec 80 % d'echec par tentative et 1 retry, 5 des 8 actions echouent
definitivement ; 11 tentatives echouent au total, dont 6 retries. Les frais des
tentatives echouees restent factures (hypothese `charge_fee_on_failure=True`) ;
`--no-fee-on-failure` permet de simuler des transactions droppees, qui ne payent
rien.

## 5. Tests

Commande demandee :

```bash
cd /tmp/opencode/lp_agents/execution
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_execution.py -q
```

Dans cet environnement, `pytest` n'est pas installe dans le venv `mg2` (pas de
`pip`). Le run effectif ajoute le site-packages utilisateur qui contient pytest :

```bash
PYTHONPATH=/home/legrandmonarqque/.local/lib/python3.12/site-packages \
  /home/legrandmonarqque/mg2/bin/python -m pytest tests/test_execution.py -q
# 62 passed in 0.16s
```

Suite complete :

```bash
PYTHONPATH=/home/legrandmonarqque/.local/lib/python3.12/site-packages \
  /home/legrandmonarqque/mg2/bin/python -m pytest tests -q
# 117 passed, 415 subtests passed in 3.28s
```

Couverture :

| Classe | Points testes |
|---|---|
| `TestPriorityFee` | plafond, CU=0, prix=0, signatures, buffer CU, equivalence `chain.FeeModel` |
| `TestActionCosts` | open/reposition/withdraw/claim/compound, loyers, slippage, cout economique, cash cost |
| `TestSlippage` | latence, bruit, tolerance, plafond, overrides withdraw/claim/compound |
| `TestFailuresAndRetries` | echec total, retry reussi, priority croissante, frais non factures, claim echoue |
| `TestBoundsAndValidation` | config et entrees invalides, bornes, numpy ints, variantes de close |
| `TestEnvironmentHooks` | `from_env`, notionnel de position, serialisation JSON |
| `TestDeterminism` | meme seed => meme resultat, timestamp/completion |

## 6. Hooks d'integration dans `env.py`

Aucun fichier coeur n'est modifie. Les hooks ci-dessous sont un guide
d'integration ; ils ne sont pas appliques. Ils sont bases sur la version de
`env.py` de cette copie (avant l'integration reward) : les hooks par fonction
(`reset`, `_apply_action`, `_close_position`, `_measure`) restent les memes,
mais les champs et lignes peuvent avoir bouge dans la copie principale.

### 6.1 Config et RNG

```python
# dans EnvConfig
execution: ExecutionConfig | None = None

# dans LPEnv.reset(), apres self.fees = FeeModel(...)
self.exec_cfg = cfg.execution or ExecutionConfig.from_env(self)
if cfg.execution is not None:
    # garder la feature log_priority alignee sur le prix effectivement paye
    self.fees = self.exec_cfg.to_fee_model()
# RNG separe : activer l'execution ne change pas la trajectoire de marche
self.exec_rng = np.random.default_rng(seed + 1_000_003 if seed is not None else None)
self.last_exec = None
```

Pour les ablations, `env.fees.priority_micro_lamports_per_cu` et
`exec_cfg.priority_micro_lamports_per_cu` doivent etre egaux : le premier alimente
la feature `log_priority`, le second les frais payes.

### 6.2 Cout et notionnel

```python
# notionnel d'un depot, en lamports Y : prix externe brut x montant X + montant Y
price_raw = self._p_ext_raw(self.decision * cfg.minutes_per_decision)
notional = int(dx * price_raw) + dy

# notionnel d'un retrait/claim : valeur au prix du pool
from meteora_lp.execution import position_notional_lamports
notional = position_notional_lamports(self.position, self.pool)
```

`position_notional_lamports` inclut les frais pendants et valorise X au prix du
bin actif. Pour un depot, on peut utiliser les montants `dx`/`dy` du wallet avant
`Position.deposit`.

### 6.3 `_apply_action` : open / reposition

Remplacer le bloc de couts par :

```python
new_arrays = self._new_bin_arrays(lower, upper)
result = simulate_open(
    self.exec_cfg,
    notional_lamports=notional,
    new_bin_arrays=len(new_arrays),
    rng=self.exec_rng,
    timestamp=self.decision * cfg.minutes_per_decision * 60,
)
self.last_exec = result
if not result.success:
    # les frais des tentatives echouees restent dus
    self.gas -= result.cost_lamports
    self.last_info["exec_error"] = result.error
    return False

# cash : frais + loyer de position immobilise + loyers BinArray ; slippage a part
self.gas -= result.cash_cost_lamports + result.slippage_lamports
self.rent_locked += result.rent_paid_lamports - result.sunken_rent_lamports
self.bin_arrays_init.update(new_arrays)
```

Le slippage peut etre deduit du gas (approche simple, ci-dessus) **ou** applique
en reduisant la valeur creditee au depot / les produits du retrait. Ne pas faire
les deux : cela compterait le slippage deux fois.

Pour un reposition, le plus simple est de garder la sequence actuelle
`_close_position()` puis ouverture, avec `simulate_withdraw` pour la fermeture et
`simulate_open` pour la reouverture. Les frais et loyers s'additionnent
correctement : le loyer de position est rendu par le close puis re-paye par
l'open.

### 6.4 `_close_position`

```python
from meteora_lp.execution import simulate_withdraw

result = simulate_withdraw(
    self.exec_cfg,
    notional_lamports=position_notional_lamports(position, self.pool),
    rng=self.exec_rng,
    timestamp=self.decision * cfg.minutes_per_decision * 60,
)
self.last_exec = result
if not result.success:
    self.gas -= result.cost_lamports
    return False

self.gas -= result.cash_cost_lamports          # negatif : rembourse le loyer
self.rent_locked -= result.rent_refunded_lamports
# ... withdraw_all + claim_fees comme aujourd'hui ...
return True
```

Adapter les appelants : `_close_position` doit renvoyer un booleen et
`_apply_action` doit abandonner l'action si la fermeture echoue. En cas d'echec,
la position reste ouverte et les frais sont deduits du gas.

### 6.5 Claim et compound

```python
from meteora_lp.execution import simulate_claim, simulate_compound

claimed_value = int(fx * price_raw) + fy
result = simulate_claim(self.exec_cfg, claimed_value, rng=self.exec_rng, timestamp=ts)
# ou simulate_compound(...) puis redepot des frais
if result.success:
    self.gas -= result.cash_cost_lamports + result.slippage_lamports
    # si compound : reduire fx/fy du slippage avant Position.deposit
```

Pour le compound, le slippage est deja dans `result.slippage_lamports` ; on peut
soit le deduire du gas, soit reduire `fx`/`fy` proportionnellement avant le
redepot. Ne pas faire les deux.

### 6.6 Retry et gas

- Le budget `EnvConfig.gas_sol` doit couvrir les retries. Avec 2 retries a 1,5x,
  le cout maximal d'une action est ~1 + 1,5 + 2,25 = 4,75 fois le cout de base.
- Verifier la faisabilite avant l'action avec une estimation deterministe :
  `estimate_fee_lamports(cfg, ExecutionAction.OPEN, len(new_arrays))` + loyers,
  puis appliquer le cout reel du resultat.
- En cas d'echec definitif, l'action ne change pas l'etat mais coute
  `result.cost_lamports`.

### 6.7 Informations a exposer

```python
self.last_info.update({
    "exec_success": result.success,
    "exec_cost_sol": result.cost_lamports / LAMPORTS_PER_SOL,
    "exec_tx_fee_sol": result.tx_fee_lamports / LAMPORTS_PER_SOL,
    "exec_slippage_sol": result.slippage_lamports / LAMPORTS_PER_SOL,
    "exec_attempts": result.attempts,
    "exec_failed_attempts": result.failed_attempts,
    "exec_latency_ms": result.latency_ms,
    "exec_error": result.error,
})
```

### 6.8 Mode recommande

1. **Integration minimale et deterministe** : `estimate_fee_lamports` pour les
   frais, `slippage_bps` applique au gas ; aucun echec. C'est le moyen le plus
   sur de calibrer sans modifier la dynamique d'entrainement.
2. **Integration stochastique** : `simulate_*` avec `exec_rng` separe, echecs et
   retries. Pour l'entrainement, utiliser `failure_probability=0` puis evaluer
   avec le taux reel ; sinon le bruit d'execution peut masquer le signal de
   reward.
3. **Evaluation** : comparer les scenarios de priority fee avec les memes seeds
   et la meme trajectoire de marche (comme le fait `execution_sim.py`).

## 7. Limites et hypotheses

- **Atomicite du bundle** : une action multi-transactions est traitee comme
  atomique. En realite, la premiere transaction peut atterrir et la suivante
  echouer ; les frais et l'etat seraient partiels.
- **Echec independant du prix** : `failure_probability` ne depend pas de la
  priority fee. Un modele de congestion devrait faire baisser `p` quand le prix
  monte (et inclure des tips Jito), ce qui n'est pas modelise.
- **Pas de MEV/Jito** : aucun tip, aucune competition de landing, aucun
  backrun.
- **Slippage** : derive de prix pendant la latence, pas un impact AMM. Les
  depots/retraits DLMM ne traversent pas de bins ; le slippage de retrait/claim
  vaut 0 par defaut.
- **CU statiques** : les CU mesures viennent de `chain.py` (LiteSVM). Les comptes
  manquants, les write-locks et la contention entre transactions ne sont pas
  modelises.
- **Loyers** : BinArray irrecuperable, position remboursable. Les loyers des
  comptes temporaires et les fermetures de comptes ne sont pas differencies.
- **Script** : trajectoire synthetique, strategie de reference, pas un backtest
  historique. Les resultats dependent du seed, de la volatilite, du turnover et
  de la largeur. Les chiffres de PnL ne sont pas des promesses de rendement.
- **Feedback** : les couts d'execution sont deduits apres coup ; ils ne changent
  pas l'etat du pool ni les frais futurs. En particulier, une action echouee dans
  le replay ne modifie pas le workload : la trajectoire suppose que toutes les
  actions reussissent et seuls les frais des tentatives sont ajoutes. Le PnL net
  du scenario a 80 % d'echec est donc une borne haute (les positions qui
  n'auraient pas ete ouvertes ne peuvent pas perdre ni gagner). Le mode compound
  du script redepose bien les frais, mais les couts ne reduisent pas le capital
  dans le moteur.
- **Pytest** : le venv `mg2` ne contient pas pytest ; le run utilise le
  site-packages utilisateur via `PYTHONPATH` (voir section 5).

## 8. Conclusion

Le module fournit une couche d'execution testable et isolee, avec des couts
coherents avec `chain.py` (verifies a l'identique pour open/close/claim) et des
scenarios qui montrent que :

- la priority fee est negligeable a bas prix mais peut devenir ~17 % du cout
  total a 5 M micro-lamports/CU sur 16 actions ;
- le slippage domine a 10 bps sur une strategie qui repositionne toutes les 2 h ;
- les loyers BinArray dominent sur un pool froid (0,14 SOL pour 2 tableaux) ;
- les echecs et retries peuvent multiplier les frais sans changer l'etat.

L'integration dans `env.py` est prete : `ExecutionConfig.from_env`,
`estimate_fee_lamports` pour une premiere etape deterministe, puis `simulate_*`
avec un RNG separe pour les echecs, retries et le slippage.
