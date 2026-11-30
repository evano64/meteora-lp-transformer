# Fine-tune de la largeur — capital et fees variables

Objectif : apprendre au modele a choisir sa **largeur de range** en fonction du
capital (50 / 200 / 1000 $) et du niveau de fees de la pool, au lieu de la
regle auto-width `4 * vol_fast`.

Le modele 5 min est **gele** ; on entraine une **tete width** (petit MLP) sur
les features du selecteur + capital + fees. C'est le premier etage d'un
fine-tune ; si ca marche, la tete est branchee dans le modele.

## Dataset

- 100 pools train, 1 episode par pool.
- 4 scenarios : `(50 $, fees x0,5)`, `(50 $, fees x2)`, `(200 $, fees x1)`,
  `(1000 $, fees x1)`.
- 6 largeurs : 1, 2, 5, 10, 20, 35 %.
- 2 400 rollouts 5 min, TP2/SL par pool.
- Features : 18 du selecteur + `log10(capital/50)`, multiplicateur de fees,
  fee rate, interaction, capital/1000.

## Ce que disent les moyennes (net TP2/SL, points de %)

| Scenario | 1 % | 2 % | 5 % | 10 % | 20 % | 35 % | Meilleure moyenne |
|---|---:|---:|---:|---:|---:|---:|---|
| 50 $, fees x0,5 | **0,458** | 0,411 | 0,351 | 0,388 | 0,422 | 0,335 | **1 %** |
| 50 $, fees x2 | 1,131 | 1,069 | 1,117 | 1,077 | 1,167 | **1,226** | **35 %** |
| 200 $, fees x1 | 0,882 | 0,782 | 0,715 | 0,847 | **0,930** | 0,926 | **20 %** |
| 1000 $, fees x1 | 0,778 | 0,800 | 0,700 | 0,755 | 0,914 | **0,925** | **35 %** |

**La largeur optimale depend bien du capital et des fees** :

- a 50 $ et fees basses, le **1 %** est le meilleur (moins de frais a couvrir,
  on cherche le +2 %) ;
- a 50 $ et fees hautes, le **35 %** est le meilleur (les frais paient le
  range large, moins de repositions) ;
- a 200 $, le **20 %** ; a 1000 $, le **35/20 %**.

Mais le **meilleur par episode** est souvent le 1 % (264/400 en TP2/SL), parce
que le cap +2 recompense les ranges serres qui touchent le TP. C'est un piege :
le 1 % gagne souvent l'episode, mais la **moyenne** favorise 20-35 % des que
les fees/capital montent. Une politique entrainee sur le "best par episode"
apprend 1 % et n'optimise pas la moyenne.

## Politiques testees

| Politique | Objectif | Val | Remarque |
|---|---|---|---|
| Classification | best width par episode (TP2/SL) | acc 57,5 %, regret 0,329 | predit 1 % pour 60/80 ; n'optimise pas la moyenne |
| **Regression** | predit le net TP2/SL de chaque largeur, choisit argmax | **1,079** vs best fixed 1,045 | predit 35 % pour 54/80, avec 20/10/5 |

La regression est la bonne formulation : elle apprend la **valeur attendue**
de chaque largeur, pas le meilleur episode bruite. Elle bat le meilleur fixed
sur la validation (1,079 vs 1,045), mais elle est encore biaisee vers 35 %.

## Test late (top-1, 36 jours, 4 scenarios)

TP2/SL final (base 1000) sur les 36 jours late, top-1 strict :

| Scenario | Policy | Auto | 20 % fixe | **35 % fixe** | Oracle |
|---|---:|---:|---:|---:|---:|
| 50 $, fees x0,5 | 1 175,5 $ | 1 206,2 $ | 1 277,7 $ | **1 307,4 $** | 1 438,0 $ |
| 50 $, fees x2 | 1 740,8 $ | 1 699,6 $ | 1 713,3 $ | **1 759,4 $** | 1 813,5 $ |
| 200 $, fees x1 | 1 553,1 $ | 1 592,7 $ | 1 696,2 $ | **1 707,3 $** | 1 754,3 $ |
| 1000 $, fees x1 | 1 661,8 $ | 1 556,9 $ | 1 726,3 $ | **1 740,6 $** | 1 763,0 $ |
| **Moyenne** | 1 532,8 $ | 1 513,9 $ | 1 603,4 $ | **1 628,7 $** | 1 692,2 $ |

**Le 35 % fixe gagne dans les 4 scenarios.** La politique apprise fait mieux
que l'auto-width en moyenne (1 533 vs 1 514 $) mais **ne bat pas le 35 %
fixe** (1 629 $), ni le 20 % (1 603 $). Elle choisit trop de 1-5 % : 60,5
repositions/jour a 50 $/fees basses, pire jour -8,67 %, contre 13,7 repositions
et -7,29 % pour le 35 % fixe.

Le dataset disait 1 % meilleur a 50 $/fees basses en moyenne par episode ; le
test top-1 late dit l'inverse. Les labels par episode sont trop bruites, et la
sequence/portefeuille favorise le range large. La politique de largeur n'est
donc **pas un gain** en l'etat.

## Sans TP — le raw explose (mais pas fiable)

Meme test, **sans TP/SL** (net brut, 36 jours, top-1, 4 scenarios) :

| Strategie | Raw moyen/jour | Raw median | Raw final (base 1000) | Pire jour | DD |
|---|---:|---:|---:|---:|---:|
| Policy (TP-trained) | +26,04 % | +2,74 % | 336 170x | −8,67 % | 6,92 % |
| Auto-width | +37,43 % | +2,70 % | 305 610x | −7,35 % | 5,94 % |
| 20 % fixe | **+37,70 %** | +3,27 % | 262 305x | −7,43 % | 5,10 % |
| 35 % fixe | +28,72 % | +2,96 % | 190 839x | −7,29 % | **3,08 %** |

Oui, sans TP on est bien a **10-37 %/jour de moyenne** (le top-5 raw du test
final etait +11 %/jour, le top-1 monte a 26-37 %). Mais :

- la **mediane n'est que +2,7 a +3,3 %/jour** ;
- les meilleurs jours font **+2 000 a +3 170 %** ; quelques episodes dominent
  la moyenne et le final ;
- le final 190k-336k x est un **artefact du fee model + outliers composes**,
  pas une expectation realiste ;
- le pire jour reste −7 a −8,7 %, et le DD 3-7 %.

Le TP2/SL n'est donc pas la pour "faire semblant" : il transforme une
distribution a queue epaisse en **~1,5 %/jour, 80 % de jours 1-2 %, DD 0,13 %**.
Sans TP, on garde la queue : plus de moyenne, mais pas un 10 %/jour stable.

La policy entrainee avec TP ne bat pas le 20/35 fixe en raw non plus :
+26 %/jour contre +37,7 % (20 %) et +28,7 % (35 %). Le 35 % a le meilleur DD
raw (3,08 %), le 20 % la meilleure moyenne.

## Verdict

- Oui, la largeur optimale **depend du capital et des fees en moyenne par
  episode** (1 % a 50 $/fees basses, 35 % a fees hautes, 20-35 % a 200-1000 $).
- Non, la politique apprise **ne bat pas le 35 % fixe** sur le test late. Le
  35 % est le baseline live-lite le plus robuste.
- Le modele actuel ne choisit pas la largeur ; l'auto-width est moins bon que
  le 35 % fixe a 50 $. Pour le live, forcer 35 % est plus simple et plus
  robuste.
- Pour une vraie politique, il faut plus de donnees (2 524 pools), une tete
  width **dans** le modele (hidden state + cond capital/fees), et un objectif
  **portefeuille**, pas le best par episode.

## Conclusion

- La largeur optimale depend du capital/fees **en theorie**, mais la politique
  apprise ne bat pas le **35 % fixe** sur le test late.
- Pour le live-lite a 50 $, forcer **35 %** est le choix le plus robuste :
  13,7 repositions/jour, pire jour -7,29 % a 50 $/fees basses, 1 307 $ sur
  36 jours.
- Le fine-tune de largeur est un proof of concept, pas un gain. Il faut plus
  de donnees et un objectif portefeuille avant de le deployer.

Fichiers : `dataset.json`, `policy_results.json`, `regression_results.json`,
`width_policy.pt`, `width_regression.pt`.
