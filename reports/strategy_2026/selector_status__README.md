# Selecteur cross-pool — etat, coordination, modele global

## Ou on en est

Le selecteur de production est un **MLP v2 de 5 571 parametres**, 18 features
par pool (retour/vol/range/volume/turnover/fee yield/swaps/taille moyenne/
drift/gap/TVL/bin_step/heure/prix). Il tourne a la **frontiere de journee** :

1. il score chaque pool a partir de l'episode precedent ;
2. il garde le **top-5** ;
3. il repartit le capital en **equal-weight** (20 % par pool) ;
4. l'executeur 5 min tourne **mono-pool** sur chaque pool, avec son sleeve.

Resultats :

| Modele | Params | Strict late top-5 | 1-2 % | Final |
|---|---:|---:|---:|---:|
| **MLP v2** | **5 571** | **+0,977 %/jour** | **61,1 %** | **1,418x** |
| Selecteur v3 (63 features) | 8 451 | +0,777 % | 36,4 % | — |
| Hierarchique 288 bougies + cross-pool | 204 387 | +0,883 % | 47,2 % | — |
| Hierarchique 800k (192d) | 729 411 | +0,670 % | 33,3 % | — |
| Cross-pool attention | ~100 k | +0,409 % | 11,1 % | — |

**Plus gros ne veut pas dire meilleur** : le MLP 5,6k bat les modeles a
200-730k sur le holdout strict. Le goulot est la **donnee/label**, pas la
capacite.

## Ce que le selecteur ne fait pas

- Il ne **switch pas de pool en intraday** : la rotation est journaliere.
- L'executeur 5 min est mono-pool : il peut `withdraw_total`, mais le capital
  reste dans le wallet jusqu'a la prochaine journee. Il ne peut pas passer a
  un autre pool dans la meme journee.
- Le selecteur ne voit pas l'etat live des positions ni les prix 5 min ; il
  voit les resumes de l'episode precedent.
- L'allocation est equal-weight, ce qui sur-pondere les pools hautes vol.
  Le test d'allocation montre qu'un **score/vol avec floor 5 % et cap 50 %**
  fait +1,133 %/jour (1,499x) et ramene le pire wallet de -7,68 % a -1,61 %
  (`runs/allocation/README.md`).

## Le probleme de coordination

Un modele unique devrait repondre a trois questions en meme temps :

1. **Ou** mettre le capital (classement cross-pool) ;
2. **Combien** par pool (allocation) ;
3. **Comment** executer (largeur, side, timing, sortie).

Aujourd'hui, (1) et (2) sont journaliers et (3) est mono-pool. Pour switcher
en intraday, il faut que (1) et (2) tournent a 5 min/1 h et que l'executeur
puisse fermer un pool et ouvrir un autre avec le meme capital. C'est un
probleme de **credit assignment** : le reward du portefeuille est partage
entre les pools, et l'action "sortir de A pour aller en B" doit etre evaluee
par rapport a ce qu'aurait fait B.

## Architecture recommandee : routeur + executeur

C'est la voie la plus sample-efficient :

- **Routeur** (nouveau) : toutes les 5 min ou 1 h, il voit les ~100-200 pools
  liquides (features roulantes 1 h/4 h/24 h : volume, fees, volatilite,
  prix, TVL, bin_step, position courante). Il sort un score par pool, un
  top-K, et des poids (score/vol, cap 50 %, floor 5 %).
- **Executeur** (existant) : le modele 5 min tourne sur chaque pool
  selectionne avec son sleeve. Si un pool sort du top-K ou si son volume/fee
  s'effondre, on `withdraw_total` et on realloue au pas suivant.
- **Risk layer** : budget de turnover, cap par pool, drawdown global. Le
  routeur doit payer le cout de rotation (1 bp/reposition + slippage) dans
  son reward.
- **Entrainement** : labels = **net forward 5 min/1 h** de l'executeur sur
  chaque pool. On peut generer ces labels en rejouant l'executeur sur des
  fenetres de 12/288 pas. C'est le vrai travail : 100-200 pools x 288 pas x
  30-60 jours = 1-3 M de pool-bars.

Cette architecture separe "ou/combien" (routeur global) et "comment"
(executeur local). Elle evite le credit assignment joint et reutilise un
executeur deja bon.

## Le modele global unique

Oui, c'est possible : un transformer qui prend un **ensemble de pools**
(chaque pool = 288 bougies + metadata + position) avec de l'attention
cross-pool, un trunk partage, et des tetes factorisees :

- tete **selection** : score par pool (pointwise) ;
- tete **allocation** : poids softmax/Dirichlet avec cap/floor ;
- tete **execution** : kind/width/side/shape/allocation par pool.

C'est un modele "set-to-set" avec une action factorisee. Pourquoi ce n'est
pas le prochain pas :

- l'espace d'action est combinatoire (quels pools + combien + quelle action) ;
- il faut un **critic centralise** et des rewards contrefactuels par pool ;
- les tests 204k/729k montrent que la capacite n'est pas le facteur limitant ;
- il faudrait **10x plus de donnees multi-pool 5 min** (pools actuels, pas
  seulement 2024-2025) pour eviter le sur-apprentissage.

Un bon compromis est un **trunk partage** : le routeur et l'executeur
partagent un encodeur, mais gardent des tetes separees. On peut commencer par
le routeur seul, puis partager le trunk si les donnees le justifient.

## Prochain experiment concret

1. **Routeur 1 h** sur les 312 pools test : generer les labels 1 h de
   l'executeur (12 pas), entrainer un petit modele (logistique/MLP/attention)
   a ranker, simuler un top-5 re-selectionne chaque heure avec les poids
   score/vol. Comparer au daily top-5.
2. Si le 1 h bat le daily, passer a **5 min** et ajouter le cout de turnover.
3. En parallele, **retrainer sur le marche DLMM 2026** : ~100-200 pools
   liquides, 5 min GeckoTerminal, features API. Le modele actuel est
   entraine sur 2024-2025 ; le univers a change.
4. Si le routeur 1 h/5 min est stable, envisager le **trunk partage** puis le
   modele global unique. Pas avant : le risque est de bruler du temps sur un
   gros modele sans labels de coordination.

## Conclusion

- Le selecteur choisit bien **ou** (top-5, +0,98 %/jour strict), mais il est
  **journalier** et **equal-weight**.
- L'allocation **score/vol cap 50 %** est un gain immediat : +1,13 %/jour,
  1,499x, pire wallet -1,61 %.
- La **coordination intraday** n'existe pas encore. Le bon prochain objet est
  un **routeur 1 h/5 min + executeur**, pas un modele monolythique.
- Un modele global unique est faisable, mais c'est un projet de **donnees**
  (labels multi-pool 5 min) avant d'etre un projet de parametres.

Fichiers : `runs/allocation/README.md`, `runs/dlmm_universe/README.md`,
`runs/best_fee_corrected/README.md`.
