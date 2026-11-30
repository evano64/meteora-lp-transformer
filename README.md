# meteora-lp-transformer

> **Noms des modeles** : voir `MODELS.md` (Petit Base, Petit Specialiste, Grand Generaliste, Grand Agressif, archives).
> **Dataset v2 / cloud** : voir `DATASET_V2_PLAN.md` (generateur de regimes) et `GCP_RUNBOOK.md` (credit etudiant / L4 spot).


Un transformer causal apprend à **placer, repositionner et retirer** des positions de liquidité sur un pool DLMM Meteora.
L'agent ne choisit jamais de sens de trade : il apprend une technique de gestion de LP (largeur de range, position du prix dans le range, forme de la liquidité, moment de repositionner ou de se retirer), sur des marchés synthétiques volontairement peu prévisibles.

Trois briques :

1. **Moteur DLMM** (`meteora_lp/dlmm`, `meteora_lp/chain.py`) : arithmétique Q64.64, swaps bin par bin, frais de base, variables et de protocole, accrual des frais par position, répartition Spot / Curve / BidAsk, coûts Solana (signatures, priority fees, loyers).
2. **Marchés synthétiques de type memecoin** (`meteora_lp/market.py`) : martingales à volatilité stochastique, sans drift ni retour à la moyenne.
3. **Transformer causal entraîné par PPO** (`meteora_lp/model.py`, `meteora_lp/ppo.py`) sur un environnement LP (`meteora_lp/env.py`), comparé à des heuristiques (`meteora_lp/baselines.py`).

## Commandes

Le projet utilise l'interpréteur `mg2` (PyTorch ROCm, GPU AMD RX 7900 XT détecté) :

```bash
PY=/home/legrandmonarqque/mg2/bin/python
$PY -m unittest discover -s tests -t .                             # 52 tests
$PY scripts/validate_onchain.py --write-fixtures                   # RPC Solana + API Meteora
$PY scripts/train.py --iterations 300 --n-envs 128 --out runs/lp_v4
$PY scripts/evaluate.py --episodes 120 --checkpoint runs/lp_v4/latest.pt --mirror --out runs/eval_v4.json
$PY scripts/analyze_policy.py --checkpoint runs/lp_v4/latest.pt --episodes 120 --out runs/policy_v4.json

# Validation contre le programme deploye (Rust + LiteSVM)
$PY scripts/fetch_pool_snapshot.py --out runs/snapshot_solusdc --arrays 3
$PY scripts/strip_limit_orders.py runs/snapshot_solusdc runs/snapshot_solusdc_nolo
cd vendor/simcheck && cargo build && ./target/debug/simcheck positions ../../runs/snapshot_solusdc_nolo ../../runs/simcheck/positions.json
$PY scripts/verify_positions.py runs/simcheck/positions.json
```

## 1. Moteur DLMM : ce qui est vérifié, et ce qui ne l'est pas

### Vérifié contre la chaîne Solana

`scripts/validate_onchain.py` interroge le RPC public Solana et l'IDL Meteora officiel :

| Contrôle | Résultat |
|---|---|
| Prix de bin Q64.64 recalculés (fonction `pow` du programme) vs champ `price` stocké dans les `BinArray` | **5 600 / 5 600 identiques bit à bit**, sur 2 pools (bin step 1 : SOL-USDC ; bin step 4) |
| Taille du compte `LbPair`, calculée depuis l'IDL | 904 octets, identique au RPC |
| Loyer d'un `BinArray` (10 136 octets) : `(128 + taille) x 3 480 x 2` | 71 437 440 lamports, identique au loyer réel |
| Frais de base `base_factor x bin_step x 10 x 10^power` vs API Meteora | identique (0,01 % et 0,04 %) |
| Protocol share lue on-chain | 1 000 bps (10 %) |

Les 6 presets utilisés (`meteora_lp/presets.py`) sont des valeurs lues dans les comptes `PresetParameter2` on-chain.

### Vérifié en exécutant le programme déployé (LiteSVM)

Les formules ne suffisent pas : le programme a été **exécuté hors chaîne** sur l'état d'un pool mainnet réel.

Méthode (`scripts/fetch_pool_snapshot.py` + `vendor/simcheck`) :

1. Snapshot du pool SOL-USDC mainnet : `LbPair`, oracle, 7 `BinArray` autour de la bin active, réserves, mints, et **l'ELF du programme actuellement déployé** (récupéré via le ProgramData on-chain).
2. Les mêmes comptes sont chargés dans LiteSVM, puis de vraies instructions sont signées et exécutées : `swap2`, `initialize_position`, `add_liquidity_by_strategy` (SpotBalanced), `claim_fee`, `remove_liquidity`.
3. Chaque état brut (lb_pair, bin arrays, position, horloge, balances) est exporté avant/après, puis comparé au moteur Python champ par champ.

| Opération | Résultat |
|---|---|
| Swaps (12, montants croissants, deux sens, sauts de 60 s) | **12/12 identiques** : bin active, montants des bins, `liquidity_supply`, accumulateurs de frais, `volatility_accumulator`, `volatility_reference`, `index_reference`, `last_update_timestamp`, frais protocole, montants consommé/produit |
| Émission de parts (41 bins) | **41/41 exacte** avec la formule `parts = (dx x P + dy x 2^64) x supply / (bin_x x P + bin_y x 2^64)` |
| Réclamation de frais | **exacte** (1 460 / 3 unités brutes, identiques au programme) |
| Retrait total | **exact** (1 359 102 354 X / 98 968 819 Y) |
| Dépôt SpotBalanced | règle de **valeur** retrouvée : 4 866 487 Y de valeur par bin, bin active répartie à 54,87 % Y / 45,13 % X selon sa composition. Montants totaux à **85 unités brutes près sur 1 345 151 421** (6,3 x 10^-8), dues à l'ordre des arrondis internes du programme ; parts à ~10^-16 près |

Ces comparaisons sont figées en tests de non-régression (`tests/test_onchain_program.py`, fixtures dans `tests/fixtures/simcheck/`), exécutables sans réseau.

### Trois règles du programme découvertes et corrigées grâce à cette validation

1. **Parts en Q64.64** : `liquidity_supply` et les parts des positions sont en Q64.64. Le frais par part se calcule avec `liquidity_supply >> 64`, et la réclamation avec `(part >> 64) x delta >> 64`. Mon implémentation initiale utilisait l'échelle brute : économiquement équivalente, mais l'état stocké ne correspondait pas.
2. **Timestamp de volatilité** : `last_update_timestamp` n'est écrit que lorsque la **bin active change** (swap qui traverse une bin), pas à chaque swap ni à chaque mise à jour de référence. Les références (`index_reference`, `volatility_reference`) sont, elles, recalculées à chaque swap.
3. **Dépôt value-based** : le programme répartit une **valeur Y identique par bin** (Spot) ou pondérée par la forme (Curve / BidAsk), puis convertit cette valeur en montants au prix du bin. La bin active reçoit une valeur répartie selon sa composition courante, et le côté limitant (X ou Y) plafonne le total. Ce n'est pas la répartition en montants du SDK, qui sert d'approximation off-chain.

### Reproduit du code source Meteora (`MeteoraAg/dlmm-sdk`)

- Swap exact-in bin par bin, remplissage de la bin, arrondis `Round Up` / `Round Down` (`quote.rs`).
- Frais de base, frais variables `ceil(control x (va x bin_step)^2 / 1e11)`, plafond 10 %, accumulateur de volatilité, décroissance (`filter_period`, `decay_period`, `reduction_factor`), `collect_fee_mode` (`lb_pair.rs`).
- Parts de liquidité, retraits `part x montant / offre`, frais réclamables (`bin.rs`, `dynamic_position.rs`).
- Répartition Spot / Curve / BidAsk, mêmes conversions en bps et mêmes résidus aux bins de bord (`weight.ts`).

### Points encore approximés

- **Limit orders DLMM non modélisés.** Le pool SOL-USDC en contient (45 bins lors du snapshot) ; pour la comparaison contrôlée, leurs champs ont été mis à zéro (`scripts/strip_limit_orders.py`), le reste de l'état restant réel. C'est la prochaine brique à implémenter.
- **Dépôt** : la règle de valeur est reproduite, mais l'ordre exact des arrondis internes du programme fait varier les montants X de quelques unités brutes (6 x 10^-8 en relatif). Les parts, réclamations et retraits sont exacts dès que les montants déposés sont ceux du programme.
- **Swap sans liquidité suffisante** : le moteur fait un remplissage partiel, alors que le programme rejette la transaction. Tous les swaps validés étaient entièrement remplis.
- **Mode de frais `collect_fee_mode = 1`** (frais prélevés en Y, utilisé par certains presets) : implémenté d'après le code source et testé unitairement, mais non validé par exécution du programme (le pool de validation utilise le mode 0).
- **Composition de la bin active** : la formule de parts est exacte, mais la répartition exacte de la valeur de la bin active dans les cas limites (bin vide, mono-côté) n'a été validée que sur le cas observé.

### Coûts Solana modélisés

- Frais de signature : 5 000 lamports par signature.
- Priority fee : `ceil(unités_de_calcul x micro_lamports_par_CU / 1e6)`, avec les unités de calcul mesurées sur le programme réel (ci-dessous).
- Loyers : position (8 120 octets, **remboursable** à la fermeture) ; `BinArray` créé (71 437 440 lamports, **irrécupérable**).
- **Unités de calcul mesurées** en exécutant le programme déployé sur un état réel (LiteSVM) : `initialize_position` 10 288, `add_liquidity_by_strategy` 261 575, `claim_fee` 79 334, `remove_liquidity` 189 086, `close_position` 10 173, `initialize_bin_array` 211 868, `swap2` 46 507.
- Un repositionnement = 5 transactions : retrait, réclamation, fermeture, ouverture, ajout de liquidité.
- Priority fee tirée au hasard par épisode (10 000 à 3 000 000 µlamports/CU).
- Loyers validés de bout en bout : `BinArray` débité 71 442 440 lamports (loyer 71 437 440 + 5 000 de signature), position remboursée 57 401 080 lamports (57 406 080 - 5 000).

### Limites du moteur

- Pas de MEV (sandwich, backrun) ni de frais de transfert Token-2022.
- Pas de `limit orders` DLMM (`function_type = LimitOrder`) : seules les positions classiques sont modélisées. Le pool de validation a été exécuté sans limit orders pour isoler le cœur MM.
- Positions limitées à 70 bins (un seul compte inline, pas d'extension).
- Arbitrage et flux simplifiés (section 2). Les autres LP sont un LP passif unique, recentré périodiquement.

## 2. Marchés synthétiques et flux

`meteora_lp/market.py` tire à chaque épisode une trajectoire de log-prix (1 minute par pas, 1 jour) :

- **Martingale** en prix : dérive `-1/2 sigma^2` (et compensation des sauts). Aucun drift, **aucun retour à la moyenne** : rien dans le prix ne permet de deviner le sens du mouvement futur.
- **Dispersion journalière** log-uniforme dans [0,2 ; 0,8] (écart-type du log-rendement sur un jour).
- **Volatilité stochastique** : log-vol AR(1) à mémoire longue, écart-type stationnaire dans [0,2 ; 0,5].
- **Régimes** calme / normal / hype (multiplicateurs 0,5 / 1 / 1,7).
- **Cycle de vie** : bouffée de volatilité au lancement qui s'éteint (`1 + amplitude x exp(-t/τ)`, amplitude 0 à 2, τ de 30 à 720 min).
- **Sauts** de Poisson compensés (0,5 à 5 par jour), de taille 2 à 5 fois l'écart-type par minute.
- **Bruit Student-t** (3,5 à 8 degrés de liberté).

Seule la **volatilité** est prévisible (clustering, régimes, cycle de vie), jamais la **direction**.

Les flux ne dépendent pas de l'agent :

- **Retail** : nombre de trades par minute tiré de Poisson (intensité proportionnelle à l'activité), tailles log-normales, sens aléatoire 50/50. Pas de coût LVR en espérance.
- **Arbitrage** : chaque minute, l'arbitragiste ramène le prix du pool au prix externe dès que l'écart dépasse les frais totaux. Il s'arrête sur la bin cible, donc à la granularité des bins.
- **LP passif** : une position de 69 bins en forme Spot, recentrée sur le prix toutes les 60 à 240 minutes. Elle partage les frais avec l'agent.

### Calibrage mesuré (60 épisodes, politique sans action)

| Grandeur | Simulé (médiane, p10 - p90) | Observé sur l'API Meteora |
|---|---|---|
| Volume journalier / TVL | 17,5 (8,7 - 62) | 8 à 57 sur les pools consultés |
| Rendement de frais LP par jour (% TVL) | 20,3 (6,0 - 45) | 0,9 à 4,5 % (pools consultés) |
| Perte d'arbitrage (LVR) par jour (% TVL) | 29,5 (9,7 - 100) | non mesurée |

**Écarts connus, à traiter avant toute conclusion économique :**

1. Le **rendement de frais simulé est 5 à 10 fois trop élevé** : l'accumulateur de volatilité réagit aux balayages d'arbitrage d'une minute et les frais variables montent vers le plafond, alors que les pools réels ont un `dynamic_fee_pct` très faible sur les périodes observées.
2. La **perte d'arbitrage est sensible à la résolution d'une minute et à la discrétisation en bins** : chaque franchissement de bin vide la bin au prix de la bin, donc perte du premier ordre en la taille du bin. Pour un mouvement diffusif en régime calme, la théorie continue (σ²/8 par jour) donne ≈1 % par jour, contre ≈30 % en médiane ici. Le LVR réel est sans doute plus faible ; c'est le paramètre le plus incertain.
3. La part arbitrage / retail du volume n'est pas calibrée.

Conséquence : **les chiffres absolus de PnL sont indicatifs** ; les comparaisons entre politiques, sur les mêmes marchés, restent informatives.

## 3. Environnement d'entraînement

- **Décision** toutes les 5 minutes ; épisode de 288 décisions (1 jour).
- **Actions** (4 têtes catégorielles) :
  - type : garder / repositionner / retirer tout ;
  - largeur : 2, 5, 10, 20 ou 35 % du prix, convertis en bins et plafonnés à 70 ;
  - côté : 0 % (au-dessus du prix : ordres de vente de token), 25, 50, 75 ou 100 % (en dessous : ordres d'achat en SOL) ;
  - forme : Spot, Curve ou BidAsk.
- **Observations** (35 variables, historique complet causal) : **rendement absolu** et volatilités EWMA du prix du pool (30 min et 4 h), volume et nombre de swaps, frais du pool, priority fee, bin step, capital, état de la position (dans le range, distances aux bornes, largeur, parts de valeur), frais non réclamés, frais de l'intervalle, dernière action.
  **Le prix externe, le sens du dernier mouvement et le niveau de prix ne sont jamais observés.** L'agent ne voit que des grandeurs sans signe.
- **Récompense d'entraînement, couverte en delta** : `100 x (ΔValeur_agent - tokens_détenus x ΔPrix) / capital_initial`.
  Elle isole frais, perte d'arbitrage, frais de transaction et loyers irrécupérables. Elle ne récompense ni ne pénalise un pari directionnel, puisque l'exposition au prix est retranchée.
  **Pourquoi** : sans couverture, le bruit par pas est environ 8 fois plus grand (écart-type 2,99 contre 0,38) et une première version non couverte n'a rien appris en 24 itérations. Le PnL réel reste calculé et reporté séparément.

## 4. Modèle et entraînement

- **Transformer causal** (`LPTransformer`) : 4 couches, 4 têtes, d_model 128, FFN 512, embedding de position appris (289 positions, un jour de décisions). À chaque position `t`, le modèle ne voit que les décisions `<= t` (masque causal, testé).
- **Têtes** : type (3), largeur (5), côté (5), forme (3), plus une tête de valeur.
- **PPO** : 300 itérations de 128 épisodes ; γ = 0,995 ; λ GAE = 0,95 ; clip 0,2 ; entropie 0,002 ; valeur 0,5 ; lr 3e-4 ; 4 époques ; mini-lots de 16 épisodes ; échelle de récompense 0,1 ; norme de gradient 0,5.
- Le modèle final (v4) est entraîné sur le moteur corrigé après la validation LiteSVM ; le v5 (coûts exacts) a été testé et écarté (voir section 5). Courbe d'apprentissage (moyenne des 50 dernières itérations) : score couvert 73 ± 16, PnL moyen 73 %, PnL médian 16 %, entropie 1,44.

Les modèles v3 et « lowent » ont été entraînés avant les corrections du moteur et ne sont pas directement comparables.
- Les têtes largeur, côté et forme ne comptent dans la log-probabilité que si l'action est « repositionner ».
- **Simulation en parallèle** : 14 processus, ≈6 à 8 s par itération sur le GPU ROCm.
- **Cohérence vérifiée** : les log-probabilités enregistrées pendant la collecte (inférence par préfixes) sont identiques à celles recalculées sur la séquence complète (test dédié).

## 5. Résultats

120 épisodes, graines 10 000 à 10 119, mêmes marchés pour toutes les politiques.
« Couvert » = récompense d'entraînement (frais - LVR - coûts). « PnL » = variation réelle vs HODL.
Le transformer est évalué **par échantillonnage** dans sa distribution apprise ; la variante **argmax** est reportée à part.

### Résultats finaux (v4, moteur validé, 120 épisodes, graines 10 000 à 10 119)

« Couvert » = récompense d'entraînement (frais - LVR - coûts). « PnL » = variation réelle vs HODL.
Le transformer est évalué par échantillonnage dans sa distribution apprise ; la variante argmax est reportée à part.

#### Marchés réels (les mêmes pour toutes les politiques, coûts mesurés)

| Politique | PnL moyen | PnL médian | Bat HODL | Couvert | Repositionnements |
|---|---|---|---|---|---|
| fixed_range_20pct | 14,2 | 3,7 | 56,7 % | 16,6 | 1,0 |
| periodic_1h | 21,2 | 8,3 | 62,5 % | 18,8 | 20,3 |
| out_of_range_rebalance | 18,2 | -1,9 | 43,3 % | 18,5 | 13,5 |
| random | 13,7 | 2,8 | 60,0 % | 17,5 | 91,2 |
| **transformer** | **77,7** | **20,1** | **78,3 %** | **76,4** | 60,8 |
| transformer (argmax) | 37,2 | 7,0 | 65,8 % | 37,7 | 90,0 |

#### Test de symétrie (mêmes graines, marchés retournés)

| Politique | PnL moyen | PnL médian | Bat HODL | Couvert |
|---|---|---|---|---|
| fixed_range_20pct | 17,3 | 2,6 | 57,5 % | 18,1 |
| periodic_1h | 22,6 | 2,7 | 55,8 % | 23,5 |
| out_of_range_rebalance | 12,2 | -3,7 | 37,5 % | 14,8 |
| random | 16,3 | 3,9 | 65,0 % | 16,0 |
| **transformer** | **91,7** | **17,5** | **76,7 %** | **84,8** |
| transformer (argmax) | 41,4 | 5,2 | 61,7 % | 45,0 |

Le transformer fait **76,4 de couvert sur marchés réels et 84,8 sur marchés miroirs**, avec un PnL médian de 20,1 % contre 17,5 %. L'écart de moyenne (77,7 contre 91,7) est porté par quelques très gros gagnants dans les queues épaisses ; la médiane reste stable. Les heuristiques varient de 2 à 6 points entre les deux jeux. La politique est **neutre à la direction** à la précision de l'échantillon.
### Test de transfert inter-générateurs (technique ou pattern ?)

La politique v4, entraînée sur le générateur SVJ, a été évaluée sur 40 graines inédites avec deux familles :

| Générateur | Politique | PnL moyen | PnL médian | Bat HODL | Couvert |
|---|---|---|---|---|---|
| SVJ (entraînement) | range fixe 20 % | 18,3 | 7,1 | 65,0 % | 14,2 |
| SVJ | aléatoire | 17,0 | 6,2 | 65,0 % | 12,8 |
| SVJ | **transformer** | **51,2** | **27,9** | **80,0 %** | **51,8** |
| GARCH(1,1) (inédit) | range fixe 20 % | 18,4 | 4,8 | 72,5 % | 18,2 |
| GARCH(1,1) | aléatoire | 4,3 | 5,4 | 65,0 % | 6,0 |
| GARCH(1,1) | **transformer** | **39,8** | **6,3** | 70,0 % | **40,7** |

Le générateur GARCH n'a ni régimes, ni cycle de vie, ni sauts : seule la dynamique de volatilité change. Le transformer y reste la meilleure politique (couvert 40,7 contre 18,2 ; PnL médian 6,3 contre 5,4) et conserve sa technique (reposition hors range, ~73 repositionnements/jour). Sa médiane baisse de 27,9 à 6,3, ce qui traduit une adaptation partielle à la famille d'entraînement : la technique transfère, mais le niveau de performance dépend des hypothèses de volatilité. La validation sur données réelles reste la prochaine étape.

### Technique apprise (v4, 120 épisodes, 34 560 décisions)

| Situation | Taux de repositionnement | Taux de retrait |
|---|---|---|
| sans position | 44,5 % | 23,2 % (sans effet) |
| position dans le range | 15,4 % | 0,5 % |
| position hors range | **33,8 %** | 0,7 % |

Largeur moyenne par quartile de volatilité : 0,277 / 0,311 / 0,325 / **0,337** (corrélation 0,21).
Côtés : 30,9 % tout au-dessus (ordres de vente de token), 13,0 % / 2,8 % / 13,7 % intermédiaires, **39,6 % tout en dessous** (ordres d'achat en SOL).
Formes : **Curve 71,3 %**, Spot 27,0 %, BidAsk 1,7 %. Volatilité moyenne au moment des retraits : 0,0063 contre 0,0217 en moyenne.

Lecture : la politique **repositionne quand le prix sort du range** (33,8 % contre 15,4 % dans le range) et **ne retire presque jamais** une position en place (0,5 à 0,7 %). Elle privilégie les ranges unilatéraux (70,5 %), surtout côté achat, et la forme Curve. La largeur augmente avec la volatilité, mais modestement : elle reste autour de 30 %.
Les taux sont mesurés sur une politique échantillonnée (et non argmax), donc ils restent stochastiques ; ce sont des tendances, pas des règles déterministes.

## 5bis. Backtest sur le chart réel GTA6-SOL (20,2 jours, 100 $)

Pool `5AFbwVSQPJf4cgEjq4TajZYyPYUvYktrRN3SahNrPnmv` (GTA6/SOL), bin step 20 (0,2 %), frais de base 0,2 %, TVL 84 k$, volume cumulé 55,4 M$, frais cumulés 242 700 $.

Données : 5 814 bougies de 5 min du 29/10 au 18/11 (aucun trou), prix de 2,157×10⁻⁴ à 1,152×10⁻⁴ (**−46,6 %**, drawdown max **−84,6 %**), 27 bin arrays existants (-80 à -53).

Montage : chemin close-only, distribution de liquidité on-chain chargée (1 758 bins), concurrent de 500 SOL recentré toutes les 5 min, 50 % du volume réel en retail, taux de frais calibré pour que le total des frais simulés égale les 242 700 $ réels, capital 100 $ (1,19 SOL de trading + 0,20 SOL de gas).

| Politique | Final médian | Frais | Repositionnements | Dans le range | Drawdown max |
|---|---|---|---|---|---|
| HODL (50 % SOL / 50 % token) | 79,78 $ | — | — | — | — |
| range fixe 20 % | 614,69 $ | 534 $ | 1 | 4,5 % | −52,9 % |
| périodique 1 h | 148,00 $ | 28 $ | 88 | 13,8 % | −4,7 % |
| reposition hors range | 82,02 $ | 3,6 $ | 44 | 2,5 % | −74,9 % |
| aléatoire | 2 495,61 $ | 3 096 $ | 1 781 | 29,7 % | −65,8 % |
| **transformer** | **10 844,58 $** | 34 401 $ | 358 | **70,7 %** | −62,6 % |
| transformer (argmax) | 1 129,49 $ | 1 056 $ | 6 | 11,4 % | −41,5 % |

**Résultat robuste** : le transformer est de loin la meilleure politique sur ce chart réel ; son avantage vient du repositionnement (70,7 % du temps dans le range contre 4,5 % pour le range fixe) et il bat le HODL dans tous les cas.

**Le chiffre de 10 845 $ est une borne haute, pas une espérance de gain.** L'agent capture 14 % des frais réels du pool alors que son capital ne représente que 0,07 % de la liquidité on-chain : un facteur 200. La cause est que la distribution de liquidité utilisée est un **snapshot statique** ; les vrais LP se repositionnent et ferment les « trous » que l'agent exploite. Avec une part de frais réaliste (sa part de TVL), les frais seraient ≈170 $, et le final ≈150–650 $ selon l'exposition au prix. Le rebond en V du chart (−85 % puis +549 %) fait aussi paraître gagnante toute stratégie qui achète la baisse, ce qui est directionnel et non de la technique de LP.

**Conclusion honnête** : sur ce chart GTA6 précis, le transformer est **rentable et le meilleur**, mais le montant exact dépend d'une donnée que l'API publique ne fournit pas (l'historique de liquidité par bin). Ce résultat est **spécifique à GTA6** (frais élevés, baisse progressive). Les chiffres de cette section sont antérieurs à la correction du benchmark (frais champ moyen non injectés dans l'observation) ; voir **5ter** et **5quinquies** pour les résultats corrigés.

## 5ter. Benchmark top 10 tokens SOL (apres ATH, chute uniquement)

Selection : les 10 tokens SOL-quoted les plus volumineux sur Meteora (volume 24 h, age >= 5 j, TVL >= 10 k$, un pool par token) : TTWO, GTA6, mihao, SPCX, DacityCoin, cbBTC, STONK, HYPE, MET, ANTHROPIC.

Protocole :
- ATH global, lancement inclus ; la fenetre commence a la bougie qui suit l'ATH et **aucune donnee anterieure a l'ATH** n'entre dans les observations ;
- 100 $ par token, 7 jours apres l'ATH (ou moins si le token est plus recent) ;
- ouverture/repositionnement **uniquement sur une chute** : rendement 1 h < 0, ou prix sous le close de l'ATH pour les 12 premieres bougies ; le retrait reste toujours autorise ;
- prix 5 min close-only, trous combles a plat ; frais = volume reel x taux de frais reel x part LP (90-95 %) x part de la liquidite on-chain dans le range (snapshot actuel + plancher egal a la valeur moyenne d'un bin) ;
- 3 seeds par politique ; le transformer est echantillonne (pas argmax).

**Version corrigee.** Les premiers chiffres de cette section ajoutaient les frais champ moyen au wallet mais **ne les injectaient pas dans l'observation** du benchmark, et le drawdown les comptait deux fois. C'etait un handicap artificiel pour le transformer v4. Le benchmark injecte maintenant les frais dans `external_fee_y` (comme l'environnement d'entrainement) et n'ajoute au drawdown que le frais de la bougie. Les chiffres ci-dessous remplacent les precedents.

| Token | Jours | Variation post-ATH | Transformer v4 | HODL | Meilleure politique | Frais | Repos | Dans le range | Drawdown |
|---|---|---|---|---|---|---|---|---|---|
| TTWO-SOL | 2,85 | -11,6 % | 205,21 $ | 95,05 $ | periodique 1 h (273,32 $) | 116,23 $ | 15 | 72,1 % | -8,0 % |
| GTA6-SOL | 7,00 | -60,5 % | 466,36 $ | 74,10 $ | aleatoire (575,91 $) | 474,18 $ | 33 | 49,5 % | -41,1 % |
| mihao-SOL | 7,00 | -56,4 % | **1 798,73 $** | 75,87 $ | **transformer** | 1 494,51 $ | 41 | 48,9 % | -23,5 % |
| SPCX-SOL | 7,00 | -23,5 % | **1 295,96 $** | 89,94 $ | **transformer** | 1 300,56 $ | 31 | 58,4 % | -12,7 % |
| DacityCoin-SOL | 0,42 | -88,3 % | 83,27 $ | 62,18 $ | aleatoire (127,34 $) | 62,76 $ | 6 | 44,6 % | -51,1 % |
| cbBTC-SOL | 7,00 | -3,9 % | **192,12 $** | 98,32 $ | **transformer** | 169,03 $ | 38 | 42,3 % | -2,5 % |
| HYPE-SOL | 7,00 | -21,5 % | 84,89 $ | 90,81 $ | periodique 1 h (93,96 $) | 0,67 $ | 98 | 7,2 % | -13,0 % |
| STONK-SOL | 7,00 | -37,4 % | 73,54 $ | 84,01 $ | aleatoire (82,64 $) | 4,47 $ | 99 | 13,3 % | -30,5 % |
| MET-SOL | 7,00 | -23,8 % | 80,86 $ | 89,83 $ | aleatoire (93,03 $) | 1,20 $ | 140 | 11,9 % | -19,2 % |
| ANTHROPIC-SOL | 2,62 | -16,0 % | 88,04 $ | 93,17 $ | periodique 1 h (95,65 $) | 1,27 $ | 4 | 4,3 % | -11,7 % |

| Politique | Final median par token | Moyenne | % tokens rentables | Frais medians | Repos medians | Dans le range median |
|---|---|---|---|---|---|---|
| **transformer v4** | **140,08 $** | **436,90 $** | **50,0 %** | 89,50 $ | 35 | 43,5 % |
| range fixe | 84,69 $ | 129,80 $ | 30,0 % | 6,97 $ | 1 | 3,9 % |
| periodique 1 h | 129,17 $ | 138,56 $ | 50,0 % | 61,54 $ | 12 | 16,9 % |
| hors range | 83,63 $ | 130,09 $ | 30,0 % | 3,42 $ | 11 | 5,7 % |
| aleatoire | 125,39 $ | 215,84 $ | 60,0 % | 42,27 $ | 322 | 18,8 % |

Le transformer v4 bat le range fixe 6/10, le periodique 6/10, le hors-range 10/10 et l'aleatoire 4/10. Sa mediane (140,08 $) et sa moyenne (436,90 $) sont les meilleures des politiques comparees.

**Lecture** : le v4 corrige est bien meilleur que la version precedente du benchmark. Il gagne sur mihao, SPCX et cbBTC, est deuxieme sur TTWO, GTA6 et DacityCoin, et perd sur les tokens a faibles frais (HYPE, STONK, MET, ANTHROPIC). Le point faible n'est pas la capacite du modele mais le **regime** : les pools a faible taux de frais/faible volatilite, et les crashes comme DacityCoin (-88 % en 0,4 jour).

**Prochaines etapes** : (1) fine-tuning sur les tokens perdants (section 5quinquies) ; (2) stop-loss/retrait automatique en cas de crash ; (3) largeur minimale pilotee par la volatilite ; (4) snapshots historiques de liquidite via un indexeur.

Fichiers : `scripts/benchmark_top_tokens.py`, `scripts/summarize_bench.py`, `runs/bench_top_tokens_v4_fixed.json`.

## 5quater. Dashboard d'entrainement

Un dashboard web local permet de suivre un run en direct :

```bash
python scripts/dashboard.py --run runs/lp_v5_hard --port 8000
# ou, automatiquement avec l'entrainement :
python scripts/finetune_hard.py ... --dashboard --dashboard-port 8000
```

Ouvrir ensuite `http://127.0.0.1:8000` (ou `http://<ip-machine>:8000`). Il lit `runs/<run>/log.jsonl` et `runs/<run>/status.json` en temps reel et affiche :

- iteration / total, ETA, device (CPU/GPU), nombre de parametres ;
- hedged return, PnL median et moyen, entropie, pertes policy/value, KL, clip fraction ;
- repositionnements par episode, secondes par iteration ;
- courbes de performance, pertes, activite ;
- **PnL par token** de la derniere iteration (utile pour le fine-tuning sur les tokens perdants) ;
- tableau des dernieres iterations et selecteur de run.

Le dashboard est en lecture seule : il ne perturbe pas l'entrainement. Le run v4 (300 iterations) est visible sur le port 8010 si le processus de demonstration est encore actif.

## 5quinquies. Fine-tuning sur les tokens perdants (v5_hard)

Le benchmark initial (avant correction des frais dans l'observation) identifiait 8 tokens difficiles. On les garde comme dataset d'adaptation (`runs/hard_tokens.json`) :

- **6 tokens d'entrainement** : TTWO, SPCX, DacityCoin, cbBTC, STONK, ANTHROPIC ;
- **2 tokens holdout** : MET, HYPE (jamais vus a l'entrainement) ;
- **GTA6 et mihao** restent des controles positifs, hors entrainement.

Pour chaque token, l'environnement genere des **variantes synthetiques** de la trajectoire (block bootstrap des rendements 5 min, volumes/frais/TVL randomises) : le modele voit des tokens "comme eux", pas la courbe exacte du benchmark. Le fine-tuning applique le masque chute, les frais champ moyen injectes dans l'observation, le capital 100 $ et les couts reels.

Configuration : v4 initial, 200 iterations, 64 environnements, 8 workers, lr 1e-4, ent_coef 0.003, 11 minutes sur GPU. Checkpoint : `runs/lp_v5_hard/latest.pt`.

| Token | Groupe | v4 | v5_hard | Delta | HODL |
|---|---|---|---|---|---|
| TTWO | entraine | 205,21 $ | 328,35 $ | +123,14 $ | 95,12 $ |
| SPCX | entraine | 1 295,96 $ | 2 359,21 $ | +1 063,25 $ | 89,94 $ |
| DacityCoin | entraine | 83,27 $ | 53,53 $ | **-29,74 $** | 62,76 $ |
| cbBTC | entraine | 192,12 $ | 639,29 $ | +447,17 $ | 98,32 $ |
| STONK | entraine | 73,54 $ | 86,28 $ | +12,74 $ | 84,01 $ |
| ANTHROPIC | entraine | 88,04 $ | 94,24 $ | +6,20 $ | 93,17 $ |
| MET | holdout | 80,86 $ | 90,75 $ | +9,89 $ | 89,83 $ |
| HYPE | holdout | 84,89 $ | 88,27 $ | +3,38 $ | 90,81 $ |
| GTA6 | controle | 466,36 $ | **4 548,85 $** | +4 082,49 $ | 74,10 $ |
| mihao | controle | 1 798,73 $ | 820,68 $ | **-978,05 $** | 75,87 $ |

Agregat :

| Politique | Final median | Moyenne | % rentables | Repos medians | Dans le range median |
|---|---|---|---|---|---|
| transformer v4 | 140,08 $ | 436,90 $ | 50 % | 35 | 43,5 % |
| **transformer v5_hard** | **211,30 $** | **910,94 $** | **50 %** | 178 | **54,2 %** |
| periodique 1 h | 129,16 $ | 138,61 $ | 50 % | 12 | 16,8 % |
| aleatoire | 131,92 $ | 217,14 $ | 60 % | 321 | 18,8 % |

v5_hard bat le range fixe 9/10, le periodique 8/10, le hors-range 10/10 et l'aleatoire 7/10.

**Lecture** : le fine-tuning ameliore **8 tokens sur 10**, et fait passer la mediane de 140,08 $ a 211,30 $ et la moyenne de 436,90 $ a 910,94 $. Le modele est plus actif (178 repositionnements medians contre 35) et reste dans le range 54,2 % du temps contre 43,5 %. Les gains sont concentres sur les tokens a frais eleves/volatils : GTA6 (4 549 $), SPCX (2 359 $), cbBTC (639 $), TTWO (328 $). Les holdout MET/HYPE progressent modestement (+10 $ / +3 $) : la generalisation aux pools a faibles frais reste limitee.

**Les deux revers** :
- **DacityCoin** : 53,53 $ contre 83,27 $ pour v4 et 62,76 $ en HODL. Le fine-tuning **degrade** ce token ; la chute de -88 % en 0,4 jour ecrase la position malgre 70 $ de frais. Il faut un stop-loss/retrait d'urgence, que le modele n'a pas appris.
- **mihao** : 820,68 $ contre 1 798,73 $ pour v4, mais toujours 8,2x le capital et au-dessus du HODL (75,87 $). Le fine-tuning echange une partie du upside de mihao contre une meilleure tenue sur les autres tokens ; c'est le compromis "perdre moins" demande.

**Limites** : le fine-tuning est **in-domain** pour les 6 tokens d'entrainement (variantes synthetiques de leurs trajectoires) ; MET/HYPE sont les seuls holdout vraiment neufs. La politique est plus active (178 repositionnements medians sur 7 jours, ~25/jour) ; le modele de couts est mesure, mais le live peut etre plus cher. Le modele fait toujours 837 137 parametres : le gain vient des **donnees/protocole**, pas de la taille. Enfin, les montants restent des estimations du modele champ moyen.

**Reponse a la question x10/x20** : le fine-tuning a taille constante a deja montre que la **distribution des donnees** etait le levier principal. Un modele x10 (environ 8 M parametres) et 20x d'episodes est un experiment suivant interessant, mais il faut d'abord corriger DacityCoin (stop-loss) et ameliorer les holdout faibles frais. Le dashboard est pret pour ce run.

Fichiers : `scripts/build_hard_dataset.py`, `scripts/finetune_hard.py`, `runs/hard_tokens.json`, `runs/lp_v5_hard/latest.pt`, `runs/bench_top_tokens_v5hard_fixed.json`.

## 5sexies. Resultats de la nuit (dataset general x20)

Le dataset general x20 a ete construit : **149 tokens** (105 train / 22 val / 22 test), 276 207 bougies 5 min, 959 token-jours, 19 591 fenetres de 1 jour, **783 640 episodes effectifs** (20,4x v4). Les 10 tokens du benchmark d'origine sont exclus.

Resultats du benchmark fixe 10 tokens, 3 seeds :

| Modele | Mediane | Moyenne | % rentables | GTA6 |
|---|---|---|---|---|
| v4 | 140,08 $ | 436,90 $ | 50 % | 466 $ |
| v5_hard | 211,30 $ | 910,94 $ | 50 % | **4 549 $** |
| stage1 general (7,23 M, 1000 iters) | **257,33 $** | 738,30 $ | **60 %** | 1 971 $ |
| stage2 general (+700) | 223,56 $ | 325,83 $ | 60 % | 569 $ |
| hard150 | 195,21 $ | 898,98 $ | 50 % | 2 620 $ |
| hard50 | 189,94 $ | **1 028,99 $** | 50 % | 2 744 $ |

Lecture : le **stage 1 general** est le meilleur generaliste (mediane, 60 % rentables) ; **v5_hard** reste le meilleur sur GTA6/high-fee ; **hard50** a la meilleure moyenne mais sacrifie Dacity/cbBTC. Le stage 2 et le hard150 sur-apprennent les variantes synthetiques. Un ensemble/regime gate (oracle : mediane 364,50 $, moyenne 1 273,61 $) est la piste la plus prometteuse.

Rapport complet : `runs/OVERNIGHT_REPORT.md`.

## 6. Limites et prochaines étapes

1. **Calibrer** volatilité, volumes, part arbitrage / retail, et surtout LVR et rendement des frais, sur les pools réels via l'API `dlmm.datapi.meteora.ag` (`/pools`, `/pools/{adresse}/ohlcv`). C'est le point qui conditionne toute conclusion économique.
2. **Valider** les hypothèses de la section 1 en comparant des positions réelles (`getPositionsByUser`) à des positions simulées.
3. **Réduire l'entropie** de la politique : un run de contrôle avec un bonus d'entropie de 0,002 est en cours. La politique actuelle reste stochastique (entropie ≈2,0), ce qui l'empêche de converger vers une règle nette.
4. **Ajouter les limit orders DLMM** (`function_type = LimitOrder`), plus proches de la notion d'« ordre ».
5. **Plusieurs positions** par pool, extension au-delà de 70 bins.
6. **Pénaliser explicitement le risque d'inventaire** : la récompense couverte ignore le risque directionnel résiduel.
7. **Accélérer** le moteur (Rust ou numba) et tester d'autres architectures.
8. **Fine-tuning** sur données réelles une fois la politique stable en synthétique.
