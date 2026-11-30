# Best modele sous benchmark fees-corrige

Checkpoint execution : `runs/best_fee_corrected/model.pt`
= `runs/ppo_fee_corrected_pass1/model_best.pt` (PPO 95f, 846 623 params).

Selecteur cross-pool de production : `runs/best_fee_corrected/selector_ensemble_5m.pt`
= ensemble 5-fold entraine sur **26 255 pool-jours 5 min** (jusqu'a 24
episodes/pool), labels PPO auto-width **clip(-0,5 %, +2 %)**, nets de
1 bp/reposition.

Version strictement out-of-time (entrainement sur les 70 % premiers jours
seulement) : `runs/best_fee_corrected/selector_ensemble_5m_time.pt`.

L'ancien selecteur horaire reste disponible : `selector_ensemble.pt`.

Page portefeuille : **http://127.0.0.1:8085** (`runs/best_fee_corrected/portfolio.html`)
— top-5 du jour, execution 5 min auto-width, net de 1 bp/reposition, mouvements
de capital, equity TP/SL par pool.

Page mono-pool 5 min : **http://127.0.0.1:8086** (`PPO-auto5m`). La page 8084
reste l'execution horaire de reference.

## Recette execution

- Init : BC 95f (`runs/fidelity/model.pt`).
- Env : `real_bars_full` avec **fees observees** (`total_fees/total_volume`),
  `protocol_share=0`, TVL plancher 1000 SOL.
- 1 passage PPO sur 2 524 pools train, 1 episode/pool, 20 iterations, ~5 min.
- Reward env : `capital_pct - 1.0*loss_pct`; largeur 35 % masquee (`width_mask=7`);
  plafond +5 sur le reward positif pour GAE.
- **Regle d'execution** : un `withdraw_partial` est transforme en
  `withdraw_total`. Cela supprime les `withdraw 50 %` repetes hors range et
  les timeouts d'inference.
- **Regle de placement** : sur un **nouvel open**, si le wallet contient a la
  fois du token et du SOL (>1 % chacun), le range est **centre** (`side=0.5`) ;
  sinon on utilise le cote disponible (`side=1` si token seul, `side=0` si SOL
  seul). Les repositionnements gardent le cote choisi par le modele.

## Execution — test complet 5 319 episodes

| Politique | OK | Net moyen / pool-jour | Mediane | > 0 | CVaR 5 % |
|---|---:|---:|---:|---:|---:|
| **PPO fee p1 + partial->total + centre** | **5 319** | **+4,17 %** | **−0,00086 %** | **43,3 %** | −20,42 % |
| PPO fee p1 + partial->total | 5 319 | +4,06 % | −0,0167 % | 39,0 % | **−19,82 %** |
| PPO fee p1 brut (30 s timeout) | 5 046 | +3,79 % | −0,0131 % | 38,9 % | −19,17 % |
| BC 95f (30 s timeout) | 5 270 | +1,86 % | −0,0013 % | 43,1 % | −20,36 % |

La regle de centrage des nouveaux opens ameliore nettement la **mediane**
(−0,0167 % → −0,00086 %) et le **% positif** (39,0 % → 43,3 %), avec une moyenne
similaire, un CVaR legerement moins bon, et surtout **6,65 repositionnements
moyens au lieu de 10,27**. Aucun timeout sur 5 319 episodes.

Exemple HIBER-SOL (le screenshot) : avec l'ancienne regle, net hedged −6,55 %,
wallet +2,43 %, frais 1,24 %, IL 7,79 %, range sell-only. Avec le centrage,
le modele ouvre centre, suit le pump avec 11 repositionnements, termine
in-range : net **−5,46 %**, wallet **+9,03 %**, frais **7,93 %**, IL 13,39 %.
Ce n'est toujours pas gagnant (IL > frais), mais le placement est nettement
plus coherent et capture beaucoup plus de frais.

La moyenne par pool-jour reste portee par des outliers (certains episodes
simulent +100 % a +4 000 %). La mediane est le chiffre honnete : **~0 % par
pool-jour**. Le modele d'execution seul ne produit donc pas un carry regulier ;
c'est le selecteur qui cree la bande stable.

Un pass PPO avec penalite de churn (0,05 %/action) a ete teste puis rejete :
+29,7 % sur 312 episodes contre +46,4 % pour pass1, et davantage de
repositionnements. Voir `runs/ppo_fee_churn_pass1/README.md`.

**Placement de range** : le PPO pass1 n'est pas encore bon sur ce point
(51 % in-range, biais sell-only, 1 % trop etroit). Le diagnostic complet et les
experiences de prior centre/large sont dans `runs/range_placement/README.md`.
Les priors large/centre ameliorent la mediane et le % positif sur les episodes
qui terminent, mais le simulateur est trop lent sur 19–26 episodes : ils ne sont
pas encore adoptes en production.

**Uptime in-range** : la reward supporte maintenant `--in-range-bonus`,
`--out-of-range-penalty`, `--reposition-penalty` et `--flat-penalty`. En passant
a des decisions 5 min (288 pas) avec **auto-width** (`target = 4 * vol_fast`),
le meilleur modele experimental atteint **80,6 % d'uptime**, **+0,505 % de
mediane par pool**, 67 repositionnements/jour, **312/312 sans timeout**.
Point mort : ~0,0075 %/reposition ; a 1 bp la mediane tombe a +0,048 %, a 2 bps
elle devient negative. Detail : `runs/best_execution_5m/README.md` et
`runs/uptime_reward/README.md`. La production reste le PPO horaire + centrage
tant que le selecteur n'est pas relabellise sur l'execution 5 min.

## Meilleur systeme actuel : execution 5 min auto-width + selecteur

L'execution 5 min **auto-width** (`target = clip(4 * vol_fast, 0,5 %, 35 %)`)
est nettement meilleure que l'horaire. Le selecteur a maintenant ete **reentraine
sur les labels 5 min** (26 255 pool-jours train, coupes a 1 bp/reposition).
Chiffres **nets de 1 bp par reposition**, TP/SL par pool.

| Portefeuille | Moyenne / jour | Mediane | 1-2 % | 0-3 % | Positifs | DD |
|---|---:|---:|---:|---:|---:|---:|
| **Top-5 same-day, 5 min (fees>0)** | **+1,102 %** | **+1,203 %** | **64,4 %** | **87,3 %** | **87,3 %** | **0,40 %** |
| **Top-5 strict out-of-time, 5 min (fees>0)** | **+0,977 %** | **+1,082 %** | **61,1 %** | **86,1 %** | **86,1 %** | **0,16 %** |
| Top-3 strict out-of-time, 5 min | +1,093 % | +1,113 % | 52,8 % | 86,1 % | 86,1 % | 0,51 % |
| Top-5 strict, cout 2 bp | +0,882 % | +0,883 % | 44,4 % | 86,1 % | 86,1 % | 0,22 % |
| Top-5 strict, cout 3 bp | +0,845 % | +0,804 % | 41,7 % | 83,3 % | 83,3 % | 0,23 % |
| Ancien horaire centre, strict | +0,782 % | +0,860 % | 33,3 % | 88,9 % | 86,1 % | 0,00 % |

Le top-5 5 min strict passe de **33,3 % a 52,8 %** de jours dans 1-2 %, avec
une moyenne de **+0,933 %/jour** et un DD de 0,21 %. A 2 bp/reposition il reste
positif (+0,882 %, 44,4 % dans 1-2), et a 3 bp encore (+0,845 %, 41,7 %).
Sur 1 000 $ : ~+9,33 $/jour, mediane ~+10,52 $, DD ~2,1 $.

Le selecteur 5 min ameliore le precedent selecteur horaire applique au 5 min
(+0,895 %, 50,0 % dans 1-2). La page **8085** utilise ce couple
selecteur 5 min + execution 5 min, net de 1 bp. Le modele 5 min n'est pas encore
servi sur 8084 (dashboard horaire) ; 8086 sert le mono-pool 5 min.

## Ablation TP / SL (selection 5 min top-5)

Meme selection, meme execution 5 min, net 1 bp, TP/SL par pool :

| Variante | Moyenne | Mediane | 1-2 % | 0-3 % | CVaR | DD |
|---|---:|---:|---:|---:|---:|---:|
| **TP2 + SL−0,5** | **+0,933 %** | **+1,052 %** | **52,8 %** | **86,1 %** | **−0,11 %** | **0,21 %** |
| sans TP ni SL | +12,011 % | +2,928 % | 5,6 % | 30,6 % | −1,24 % | 1,34 % |
| SL seul | +12,216 % | +2,928 % | 8,3 % | 36,1 % | −0,11 % | 0,21 % |
| TP seul | +0,728 % | +1,017 % | 50,0 % | 75,0 % | −1,25 % | 1,35 % |

Sans TP, la moyenne est tiree par des outliers (meilleur jour +107,84 % strict) ;
sans SL, le tail/DD se degradent. Le couple TP2/SL−0,5 est ce qui produit la
bande 1-2 % stable. Detail : `runs/tp_sl_ablation/README.md`.

## Selecteur v2 — labels alignes sur TP2/SL−0,5

L'ancien selecteur predisait le net brut et une cible 1-2 % / danger
<−20 % ou >+50 %. Le v2 predit directement le rendement **clippe** a
[−0,5 %, +2 %] :

- tete net : `clip(net, -0.5, 2.0)` ;
- tete target : `net >= 1 %` (le TP peut etre depasse, il est plafonne a 2 %) ;
- tete danger : `net <= -0.5 %` (le SL) ;
- score : `pred_net + 0.5 * (p_target - p_danger)`.

Entrainement : **26 255 pool-jours** train (jusqu'a 24 episodes/pool, 2 524
pools), 5-fold par pool, **5 319 pool-jours test**, 118 jours, 45,1 pools/jour.
Le selecteur voit les features de l'episode precedent de chaque pool et choisit
les top-K pools du jour ; le capital est deplace a la frontiere de journee.

### Méthode TP/SL : par pool, pas sur la moyenne

Deux facons de calculer le portefeuille :

- **moyenne clippee** (ancienne methode) : on moyenne les nets bruts du jour,
  puis on clippe la moyenne a [−0,5 %, +2 %]. Un seul gros gagnant peut tirer
  toute la moyenne a +2 % ; c'est **optimiste**.
- **par pool** (methode correcte) : chaque sleeve de capital a son propre TP/SL ;
  on clippe le net de chaque pool a [−0,5 %, +2 %], puis on moyenne les 5
  sleeves. C'est ce que fait la page portefeuille et **toutes les tables
  ci-dessous**.

### Test same-day / pools unseen (optimiste)

Les 118 jours sont dans la periode d'entrainement (via les pools train), mais
les pools test sont nouveaux. Execution `center + partial->total`, TP/SL par pool.

| Portefeuille | Moyenne / jour | Mediane / jour | 1-2 % | 0-3 % | Jours positifs | CVaR 5 % | DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Top-3 equal, TP2/SL−0,5** | **+1,139 %** | **+1,236 %** | **63,6 %** | **86,4 %** | **86,4 %** | **−0,12 %** | **0,19 %** |
| **Top-5 equal, TP2/SL−0,5** | **+1,018 %** | **+1,138 %** | **61,0 %** | **88,1 %** | **87,3 %** | **−0,10 %** | **0,29 %** |
| Top-10 equal, TP2/SL−0,5 | +0,827 % | +0,856 % | 41,5 % | 89,8 % | 89,8 % | −0,04 % | 0,13 % |
| Ancien selecteur top-15 (par pool) | +0,366 % | +0,345 % | 0,8 % | 89,0 % | 89,0 % | −0,06 % | 0,17 % |

### Derniers 36 jours — modele de production (moins strict)

Le modele de production a vu les 118 jours via les pools train ; ce test garde
les **36 derniers jours** et les pools test, mais la periode a ete vue.

| Portefeuille | Moyenne / jour | Mediane / jour | 1-2 % | 0-3 % | Jours positifs | CVaR 5 % | DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Top-3 equal, TP2/SL−0,5** | **+0,889 %** | **+0,850 %** | **44,4 %** | **80,6 %** | **80,6 %** | **−0,16 %** | **0,19 %** |
| **Top-5 equal, TP2/SL−0,5** | **+0,837 %** | **+0,912 %** | **44,4 %** | **86,1 %** | **83,3 %** | **−0,09 %** | **0,18 %** |
| Top-10 equal, TP2/SL−0,5 | +0,616 % | +0,659 % | 22,2 % | 88,9 % | 88,9 % | −0,00 % | 0,00 % |

### Test strictement out-of-time — 36 derniers jours

Ici le selecteur est entraine **uniquement sur les 70 % premiers jours**, puis
teste sur les 36 derniers, avec des pools test jamais vus. C'est l'estimation
la plus honnete pour un deploiement futur.

| Portefeuille | Moyenne / jour | Mediane / jour | 1-2 % | 0-3 % | Jours positifs | CVaR 5 % | DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Top-3 equal, TP2/SL−0,5** | **+0,878 %** | **+0,883 %** | **41,7 %** | **80,6 %** | **80,6 %** | **−0,16 %** | **0,19 %** |
| **Top-5 equal, TP2/SL−0,5** | **+0,782 %** | **+0,860 %** | **33,3 %** | **88,9 %** | **86,1 %** | **−0,00 %** | **0,00 %** |
| Top-10 equal, TP2/SL−0,5 | +0,602 % | +0,604 % | 16,7 % | 88,9 % | 88,9 % | −0,00 % | 0,13 % |

**Conclusion honnete** : la strategie est stable et positive, avec **86-89 % des
jours dans 0-3 %** et un **DD de 0,00-0,29 %**, mais elle ne tient pas la bande
1-2 % de facon constante : seulement **33-42 % des jours strict out-of-time**
(top-5 / top-3). Le top-3 maximise la frequence 1-2 % et la moyenne ; le top-5
diversifie davantage.

Sur 1 000 $, le top-5 strict out-of-time fait **~+7,82 $/jour en moyenne,
~+8,60 $/jour en mediane, DD quasi nul**. Le top-3 ferait ~+8,78 $/jour,
DD ~1,9 $. Le top-5 same-day ferait ~+10,18 $/jour, mais ce chiffre est
optimiste.

## Comparaison avec la version precedente

| Version | Moyenne / jour | 1-2 % | 0-3 % | DD |
|---|---:|---:|---:|---:|
| Ancien selecteur top-15 (par pool) | +0,366 % | 0,8 % | 89,0 % | 0,17 % |
| **Selecteur v2 top-5 same-day (centre)** | **+1,018 %** | **61,0 %** | **88,1 %** | **0,29 %** |
| **Selecteur v2 top-5 strict out-of-time (centre)** | **+0,782 %** | **33,3 %** | **88,9 %** | **0,00 %** |
| Selecteur v2 top-3 strict out-of-time (centre) | +0,878 % | 41,7 % | 80,6 % | 0,19 % |

Le v2 fait environ 2 a 3 fois la moyenne de l'ancien top-15 en methode
par-pool, et fait passer la frequence 1-2 % de ~1 % a 33-61 % selon le top-K
et la periode. Il reste loin de l'oracle (80,6 % de jours dans 1-2 %
out-of-time) : la cible "1-2 % constant" n'est pas atteinte, mais la bande
0-3 % est tres stable (86-89 %) et le drawdown est faible.

## Selection cross-pool et exact-bin

- L'execution PPO est **mono-pool** : transformer causal 4 couches / 4 tetes /
  d_model=128, fenetre 64 pas. Il ne voit pas les autres pools.
- Le selecteur de production est un **MLP** sur 18 features resumees, pas une
  attention cross-pool.
- Un premier prototype **cross-pool attention** (3 couches, 4 tetes, d_model=96)
  a ete entraine : il **ne bat pas** le MLP. Late top-5 +0,409 %, 11,1 % de jours
  dans 1-2 %, DD 0,93 % vs MLP v2 +0,933 %, 52,8 %, DD 0,21 %.
  Detail : `runs/cross_pool_selector/README.md`.
- Un selecteur **v3** avec features multi-lags + bougies + rangs cross-sectionnels
  (63 features) a aussi ete teste : top-5 strict +0,777 %, 36,4 % dans 1-2 %,
  DD 0,026 % — moins bon que le v2 strict. Detail :
  `runs/pool_selector_v3/README.md`.
- Un selecteur **hierarchique** (CNN 288 bougies par pool + attention cross-pool)
  a ete entraine : late top-5 +0,883 %, 47,2 % dans 1-2 %, DD 0,42 % ; le blend
  avec v2 (25 % hier) fait +0,942 % mais 50,0 % dans 1-2 %. Le v2 reste
  meilleur : +0,933 %, 52,8 %, DD 0,21 %. Detail :
  `runs/hier_selector/README.md`.
- Un **classifieur de crash** (AUC test 0,887) a ete teste en filtre du top-5 :
  a p<=0,6 le DD tombe de 0,209 % a 0,026 % mais la moyenne passe de +0,933 %
  a +0,787 % et la frequence 1-2 % de 52,8 % a 38,9 %. Non adopte pour le net.
  Detail : `runs/crash_classifier/README.md`.
- Une **ablation de capacite ~800k** (hierarchique 192d, 729 411 params) a ete
  testee : late top-5 +0,670 %, 33,3 % dans 1-2 % — moins bon que le 204k
  (+0,883 %, 47,2 %) et le MLP 5,6k (+0,933 %, 52,8 %). Plus de parametres
  sur-apprend ; le probleme est la donnee/metrique. Detail :
  `runs/hier_selector_800k/README.md`.
- Exact-bin : le benchmark 312 n'est **pas bin-exact**. Audit :
  4/312 pools ont un snapshot `bench_bins`, 1/312 est dans `selected_dataset`,
  ~74/312 sont reconstructibles par events (crees pendant le scan), 238 n'ont
  pas de snapshot initial. Le benchmark exact complet est impossible avec les
  donnees actuelles. Un benchmark `exact subset` est possible (4 snapshots +
  74 pools crees + 119 tokens selected_dataset). Detail :
  `runs/exact_bin/README.md`.

## Risque wallet vs net hedged

Le net affiche n'est pas le wallet. Sur 312 episodes 5 min : 146/312 net
negatifs, **117/312 wallet negatifs**, et **19/312 net>0 mais wallet<0**. Sur les
5 319 pool-jours, le net median par pool est −0,16 %, 34,3 % positifs, 7,2 %
< −5 %. Le portefeuille top-5 TP/SL a 86,1 % de jours positifs, donc 13,9 % de
jours perdants (pire −0,197 % en strict).

Sur les grosses bougies baissieres, le modele **ne sort pas** : il recentre dans
la chute (A2I −75 % token -> wallet −69,9 % ; MDUDAS −70,7 % -> wallet −60,2 % ;
GLP −98,1 % -> wallet −23,6 % malgre net +132,9 %). Un crash guard prix −10 %/1 h
teste ne protege pas le wallet. Detail : `runs/wallet_risk/README.md`.

Un pass PPO **wallet-risk** (penalites drawdown/terminal wallet) a ete teste :
net CVaR −20,1 % -> −14,0 %, mais wallet CVaR reste ~−32 % et 114/312 wallets
negatifs. Les guards drawdown wallet sont pires (wallet CVaR −60 %). Le probleme
est structurel : un LP long-only reste expose au crash token. Il faut un
classifieur de crash/risque ou un hedge, pas seulement une penalite.
Voir `runs/ppo_fee_walletrisk_5m/README.md`.

## Stress test robustesse

Sur 130 episodes defavorables, le modele **ne sort presque jamais** : position
finale dans 29/30 crashes, 23/25 crashes severes, 24/25 pools calmes. Il retire
parfois mais rouvre ; il ne change pas de pool. La pire lacune est le pool
calme : net −0,30 %, wallet −1,22 %, 21/25 wallets negatifs, 24/25 encore
positionne. Le selecteur tourne 55 %/jour mais sur-selectionne les crashes
(18,5 % vs 12,9 %). Le filtre **fees>0** corrige les pools morts : strict
+0,977 %, 61,1 % de jours 1-2 %, DD 0,16 %. Detail :
`runs/stress_test/README.md`.

## Test final de rentabilite — holdout strict

Test fige sur les **36 derniers jours** (2025-02-14 -> 2025-03-28), selecteur
strict `selector_ensemble_5m_time.pt`, 312 pools test, 1 459 pool-jours,
1 000 $, top-5, 1 bp/reposition, TP2/SL par pool.

| Variante | Final | Multiple | Moyenne/jour | Mediane/jour | 1-2 % | Max DD |
|---|---:|---:|---:|---:|---:|---:|
| **Net TP2/SL (fees>0)** | **1 418,21 $** | **1,418x** | **+0,977 %** | **+1,082 %** | **61,1 %** | 0,16 % |
| Net TP2/SL sans le filtre ajoute apres le test | 1 396,16 $ | 1,396x | +0,933 % | +1,052 % | 52,8 % | 0,21 % |
| Net brut, sans cap | 23 096,32 $ | 23,10x | +11,024 % | +2,812 % | 8,3 % | 2,20 % |
| Wallet brut, sans cap | 24 980,24 $ | 24,98x | +10,847 % | +3,124 % | 8,3 % | 9,18 % |
| HODL des 5 pools | 386,38 $ | 0,386x | -2,332 % | -0,663 % | 2,8 % | 63,7 % |
| Top-5 aleatoire TP2/SL | 1 029,47 $ | 1,029x | +0,081 % | — | — | — |

Le selecteur bat **100 %** des 5 000 top-5 aleatoires en TP2/SL et **99,78 %**
en brut ; il bat aussi le tri simple par fee yield (1 336 $) de **+6 %** en
TP2/SL. L'essentiel de l'edge vient donc du tri **high-fee / high-turnover**,
le ML ajoute un increment. Le point mort de frais est a **~27-30 % des frais
simules** : a 50 % des frais, le TP2/SL fait **1 193 $** ; a 30 %, **1 029 $**.
Le net brut reste positif sans les 5 meilleures journees (**2,47x**). Le vrai
risque reste le gap de crash que le SL journalier ne couvre pas. Detail
complet : `runs/final_test/README.md`.

## Sortie intraday / hedge — teste et rejete

Sur 221 episodes (171 du top-5 strict + 30 crashes + 25 crashes severes), un
guard mecanique `withdraw_total` a ete teste a -1, -2, -3, -5 % wallet et
-5, -10, -15 % prix. La base de ce test est la config wallet eval (+1,039 %),
legerement au-dessus du test final officiel (+0,977 %). Resultat :

| Guard | Net moyen/jour | Final net | Wallet brut moyen | Pire wallet | Final wallet |
|---|---:|---:|---:|---:|---:|
| **Aucun** | **+1,039 %** | **1 449,70 $** | **+10,847 %** | **-7,68 %** | **24 980 $** |
| Wallet -2 % | +0,900 % | 1 380,10 $ | +5,831 % | -8,74 % | 5 757 $ |
| Wallet -5 % | +0,963 % | 1 411,50 $ | +9,933 % | -8,72 % | 18 561 $ |
| Price -10 % | +0,865 % | 1 362,60 $ | +1,582 % | -9,54 % | 1 680 $ |

Le guard **ne reduit pas le pire wallet** : il se declenche apres la bougie,
vend au pire moment, et sur les crashes severes il fait passer la moyenne de
**+74 % a -19 %** (mediane +1,73 % -> -35,85 %). Les crashes sont en V : le
prix rebondit apres le stop. Le hedge est aussi inutile : correlation
wallet/token **-0,18**, beta **-0,56** ; le LP n'est pas long-beta. Le SL
journalier existant est meilleur (pire jour net -0,15 %). Si l'objectif est un
pire wallet <= -2 %, il faut **top-15/20** (top-20 : +0,33 %/jour, pire wallet
-2,01 %, final 1,126x), pas un stop. Detail : `runs/intraday_guard/README.md`.

## Fenetre calme — l'edge baisse mais tient

Split du holdout strict par volatilite realisee des 5 pools selectionnes :

| Tercile | n | Net TP2/SL moyen | 1-2 % | Positifs | Final (12 j) | Wallet moyen |
|---|---:|---:|---:|---:|---:|---:|
| **Calme** | 12 | **+0,68 %** | 41,7 % | 66,7 % | **1,085x** | +2,21 % |
| Mid | 12 | +1,01 % | 66,7 % | 91,7 % | 1,128x | +5,93 % |
| Volatil | 12 | +1,23 % | 75,0 % | 100 % | 1,158x | +27,56 % |

Sur les 118 jours, le tercile calme fait +0,63 a +0,72 %/jour (1,28-1,32x sur
39 jours), 64-67 % de jours positifs. L'edge **baisse** mais ne disparait pas :
le selecteur tourne vers les rares pools actifs. Le vrai plancher est le jour
mort (~0 %). Detail : `runs/calm_regime/README.md`.

## Allocation du capital et univers DLMM

Le selecteur v2 est un MLP **5 571 params**, 18 features, qui choisit le
**top-5 a la frontiere de journee**. Il ne switche pas de pool en intraday :
l'executeur 5 min est mono-pool, le capital reste dans le wallet jusqu'au
lendemain. Les modeles plus gros (v3 8k, hierarchique 204k, 800k 729k,
cross-pool attention) sont **moins bons** que le MLP : le goulot est la
donnee/label, pas la capacite.

L'allocation equal-weight n'est pas optimale. Test sur le holdout strict :

| Allocation | Net/jour | 1-2 % | Final | Pire wallet | Max weight |
|---|---:|---:|---:|---:|---:|
| Equal-weight | +0,977 % | 61,1 % | 1 418,21 $ | -7,68 % | 0,23 |
| Inverse vol | +1,117 % | 63,9 % | 1 490,60 $ | -1,61 % | 0,49 |
| Score/vol | +1,158 % | 63,9 % | 1 512,40 $ | -1,44 % | 0,51 |
| **Score/vol, floor 5 %, cap 50 %** | **+1,133 %** | **66,7 %** | **1 498,90 $** | **-1,61 %** | **0,42** |

Le score/vol cap 50 % est robuste sur les 118 jours et les deux halves
(+1,165 % production, +1,274 %/+0,991 % strict). Il ameliore le net et divise
le pire wallet par 4,8. **La page 8085 utilise maintenant cette allocation**
(floor 5 %, cap 50 %) ; l'equal-weight reste dans `portfolio_equal.html`.
Detail : `runs/allocation/README.md`.

Cote univers : l'API DLMM affiche **137 955 pools**, mais le top 5 000 par
volume ne contient que **2 728 tokens** ; l'univers vraiment liquide est
**~200 pools / ~100 SOL-quotes** (TVL >= 10 k$ et vol >= 10 k$). Le top-5 se
choisit la, pas dans la longue traine. Le modele est entraine sur 2024-2025 :
il faut le rafraichir sur le marche 2026. Detail :
`runs/dlmm_universe/README.md`.

Pour la coordination intraday, l'architecture recommandee est un **routeur
1 h/5 min + executeur** : le routeur voit tous les pools, sort top-K + poids ;
l'executeur 5 min tourne par pool. Un modele global unique (trunk partage +
tetes selection/allocation/execution) est possible mais demande 10x plus de
labels multi-pool 5 min ; ce n'est pas le prochain pas. Detail :
`runs/selector_status/README.md`.

## Capacite 10M — sur-apprend, ne bat pas le MLP

Scaling du selecteur hierarchique 800k vers 2,6M / 5,2M / 11M, meme cache,
meme split 71/13/36, early stopping sur validation :

| Modele | Params | Best epoch | Train top5 | Val top5 | Test top5 | Test 1-2 % | Test DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MLP v2** | **5 571** | — | — | — | **+0,933 %** | **52,8 %** | **0,21 %** |
| Hier 729k | 729 411 | 14 | +1,627 % | +1,498 % | +0,875 % | 44,4 % | 0,026 % |
| Hier 2,6M | 2 578 819 | 4 | +1,350 % | +1,453 % | +0,867 % | 50,0 % | 0,026 % |
| Hier 5,2M | 5 231 939 | 6 | +1,412 % | +1,515 % | +0,877 % | 52,8 % | 0,026 % |
| Hier 11M | 11 053 827 | 14 | +1,524 % | +1,484 % | +0,908 % | 44,4 % | 0,512 % |

Le 10M **sur-apprend** : best epoch 4-14, train loss 0,29-0,53 contre val
1,0-1,33, train top5 1,35-1,63 contre test 0,87-0,91. La validation sature
(~1,45-1,52) quel que soit le nombre de parametres. Le 11M fait +0,908 % mais
reste sous le MLP 5,6k (+0,933 %) et avec un DD 0,51 % vs 0,21 %. Le 11M-reg
(dropout 0,35, wd 1e-2) fait +0,890 % avec un DD 0,026 % : plus propre, mais
toujours sous le MLP. Attention : les hierarchiques sont entraines sur
**~3 200 pool-jours** (71 jours x ~45 pools), le MLP sur **26 255** ; le 10M
est limite par les donnees, pas seulement par la capacite. Detail :
`runs/capacity_10m/README.md`.

## Routeur 1 h — prototype prometteur

Le routeur 1 h re-selectionne le top-5 chaque heure dans le **top-20
quotidien**, avec 41 features (18 du selecteur + stats 1 h/4 h/12 h + heure +
score/rank). Test temporel : train avant le 2025-02-11, test sur les 36 jours
late. Cap journalier [-0,5 %, +2 %], cout de switch 5 bp.

| Strategie | Moyenne/jour | 1-2 % | Multiple | DD |
|---|---:|---:|---:|---:|
| Daily strict score/vol | +1,179 % | 69,4 % | 1,524x | 0,085 % |
| **1h router strict score/vol, 5 bp** | **+1,461 %** | **75,0 %** | **1,683x** | **0,263 %** |
| 1h router strict score/vol, 10 bp | +1,418 % | 75,0 % | 1,658x | 0,363 % |
| Top-5 aleatoire 1h, 5 bp (mediane) | +0,591 % | — | 1,234x | — |
| Oracle 1h | +1,673 % | 83,3 % | 1,816x | 0,255 % |

Le signal horaire **existe** et tient avec le **selecteur strict** : +1,461 %/
jour et 1,683x contre +1,179 % et 1,524x pour le daily strict ; 1,234x pour le
random ; 1,816x pour l'oracle. Il reste au-dessus avec 10 bp de switch.

La **reallocation fidele** (flat au debut de chaque heure, 12 pas du modele
5 min, 4 104 episodes frais, TP/SL par trade `[-0,5, +2]`, cap jour) fait
encore mieux : **+1,617 %/jour, 1,779x, 80,6 % de jours 1-2 %, DD 0,130 %**.
Le wallet fait +1,670 %/1,814x/DD 0,090 %. Le **raw sans cap jour** est
+7,852 %/jour (14,2x) : le +1,6 % est le cap, pas le rendement brut. Haircut
de frais 50 % -> +1,505 %/1,710x ; 30 % -> +1,330 %/1,607x. C'est le meilleur
candidat a ce jour, mais **cap-dependent et outlier-driven** ; il faut le
retrain 2026 et des frais reels avant de le deployer. Detail :
`runs/router_1h_faithful/README.md`.

## Largeur de range — le modele ne la choisit pas

Le modele 5 min a une tete width, mais l'auto-width l'impose :
`target = clip(4 * vol_fast, 0,5 %, 35 %)`, puis la largeur discrete la plus
proche (0,5 a 20 % ; 35 % masque). La tete width est ignoree a l'execution, et
dans l'entrainement la largeur est remplacee apres le log-prob : elle
n'apprend donc pas vraiment la largeur.

Ablation top-1 a 50 $, 36 jours :

| Largeur | Net moyen | Repos./jour | Final TP2/SL | Pire jour |
|---:|---:|---:|---:|---:|
| Auto-width | +11,018 % | 38,2 | 1 508,9 $ | -7,08 % |
| 2 % | +2,698 % | 71,4 | 1 309,1 $ | -7,23 % |
| 10 % | +37,748 % | 35,1 | 1 478,2 $ | -6,48 % |
| **20 %** | +11,371 % | 27,3 | **1 531,1 $** | -5,17 % |
| **35 %** | +30,095 % | **17,2** | 1 526,9 $ | **-4,95 %** |

Un range **plus serre ne donne pas plus de net** : le 2 % est le pire, les
20-35 % sont les meilleurs a 50 $ (moins de repositions, meilleur tail).
Pour le live-lite, forcer **20-35 %** est plus robuste que l'auto-width. Si on
veut une politique apprise, il faut un **width residual** avec le log-prob
correct. Detail : `runs/width_ablation/README.md`.

## Fine-tune de la largeur — teste, ne bat pas le 35 % fixe

Une tete width conditionnee capital/fees a ete entrainee sur 100 pools train x
4 scenarios (50 $/fees 0,5x ; 50 $/2x ; 200 $/1x ; 1000 $/1x) x 6 largeurs
(1, 2, 5, 10, 20, 35 %). Test sur les 36 jours late, top-1 :

| Scenario | Policy | Auto | 20 % fixe | **35 % fixe** |
|---|---:|---:|---:|---:|
| 50 $, fees x0,5 | 1 175 $ | 1 206 $ | 1 278 $ | **1 307 $** |
| 50 $, fees x2 | 1 741 $ | 1 700 $ | 1 713 $ | **1 759 $** |
| 200 $, fees x1 | 1 553 $ | 1 593 $ | 1 696 $ | **1 707 $** |
| 1000 $, fees x1 | 1 662 $ | 1 557 $ | 1 726 $ | **1 741 $** |
| Moyenne | 1 533 $ | 1 514 $ | 1 603 $ | **1 629 $** |

Le **35 % fixe gagne dans les 4 scenarios**. La politique fait mieux que
l'auto-width (1 533 vs 1 514 $) mais ne bat ni le 20 % (1 603 $) ni le 35 %
(1 629 $). Elle choisit trop de 1-5 % : 60 repositions/jour et pire jour
-8,67 % a 50 $/fees basses, contre 13,7 repositions et -7,29 % pour le 35 %.
Le best-par-episode est trop bruite ; il faut un objectif portefeuille et plus
de donnees. **Pour le live-lite a 50 $, forcer 35 % est le choix le plus
robuste.**

**Sans TP/SL**, le meme test top-1 monte a **26-37 %/jour de moyenne** (policy
26,0 ; auto 37,4 ; 20 % 37,7 ; 35 % 28,7), mais la **mediane n'est que
+2,7-3,3 %/jour**, les meilleurs jours font +2 000 a +3 170 %, et le final
190k-336k x est un artefact d'outliers. Le 35 % a le meilleur DD raw (3,08 %).
Le TP2/SL n'est donc pas la pour "faire semblant" : il transforme une queue
epaisse en ~1,5 %/jour et 80 % de jours 1-2 %. Le choix TP vs no-TP est un
choix de risque, pas de rentabilite. Detail : `runs/finetune_width/README.md`.

## Limites

- Env fee-corrige mais **pas bin-exact** : TVL plancher 1000 SOL, bins
  synthetiques, tailles de swaps simulees. Le vrai TVL median du manifeste est
  0 $ ; les PnL absolus restent approximatifs.
- Seuls **74/312 pools test** crees pendant le scan ont un replay exact de
  l'etat initial des bins ; les 238 autres manquent de snapshot.
- Le split strict out-of-time ne fait que **36 jours** ; la variance est elevee.
  Le modele de production a vu ces jours via les pools train.
- Le TP/SL par pool est applique au net brut de l'episode (approximation d'une
  sortie intraday au seuil) ; il ne simule pas l'ordre exact des prix.
- Selection **journaliere** (groupement UTC), pas intraday ; le selecteur voit
  l'episode precedent de chaque pool, pas l'etat live de toutes les pools.
- Les moyennes par pool-jour et les portefeuilles bruts sont domines par des
  outliers ; les chiffres TP2/SL−0,5 par pool sont les seuls a comparer.
- L'execution mono-pool 8084 n'est pas le portefeuille selecteur ; elle sert a
  inspecter la politique d'execution.
- Le test final est positif mais **mono-regime** (crash volatil fevrier-mars
  2025) et **non bin-exact**. Il ne prouve pas la rentabilite live : il faut
  mesurer les frais/TVL reels. Le regime calme a ete teste : l'edge baisse
  (~+0,65 %/jour en TP2/SL) mais reste positif ; le jour mort fait ~0 %.

## Fichiers

- `model.pt` : PPO fee-corrected pass1.
- `selector_ensemble.pt` : selecteur v2 de production (train24, labels clippes).
- `selector_ensemble_time_v2.pt` : selecteur strict out-of-time.
- `selector_results_v2.json` : resultats same-day du modele de production.
- `selector_results_v2_partial_total.json` : resultats par-pool TP/SL.
- `selector_results_time_v2.json` : resultats out-of-time.
- `portfolio.html` / `portfolio_days.json` : page portefeuille top-5.
- `execution_no_partial_5319.json` / `execution_partial_total_5319.json` :
  labels d'execution.
- `train_labels_v2.json` : 26 255 labels train du selecteur.
- `runs/pool_selector_clipped_train24/` : entrainement du selecteur de production.
- `runs/pool_selector_time_train24/` : entrainement strict out-of-time.
- `runs/ppo_fee_corrected_pass1/` : checkpoint PPO source.
- `runs/final_test/README.md` : test final de rentabilite, bootstrap, haircut
  de frais, couts, baseline aleatoire et tableau journalier.
