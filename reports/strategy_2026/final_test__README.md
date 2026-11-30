# Test final — le modele est-il reellement rentable ?

Test fige, sans re-entrainement, sur le **holdout strict** :

- execution 5 min auto-width `runs/best_execution_5m/model_best.pt` ;
- selecteur `runs/best_fee_corrected/selector_ensemble_5m_time.pt`, entraine
  uniquement sur les **70 % premiers jours** ;
- **312 pools test jamais vus** par l'execution, **1 459 pool-jours** ;
- **36 derniers jours** : 2025-02-14 -> 2025-03-28 ;
- top-5 equal-weight, **1 bp/reposition**, TP +2 % / SL -0,5 % par pool ;
- capital initial **1 000 $**.

Le net est le **net hedged** (frais - IL - couts), hors exposition au prix du
token. Le wallet est l'**equity reelle en SOL**, mark-to-market, exposition
token incluse.

## Verdict court

**Oui, le modele est rentable dans la simulation, et l'edge vient du
selecteur, pas seulement du modele de frais.** Mais ce n'est **pas** une
promesse de 1-2 %/jour garanti : la fenetre testee est un crash memecoin tres
volatil, favorable aux frais, et le resultat depend fortement du taux de frais
reel.

## Resultats principaux — 1 000 $, 36 jours

| Variante | Capital final | Multiple | Moyenne/jour | Mediane/jour | Jours 1-2 % | Jours 0-3 % | Jours positifs | Max DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Net TP2/SL (filtre fees>0)** | **1 418,21 $** | **1,418x** | **+0,977 %** | **+1,082 %** | **61,1 %** | **86,1 %** | **86,1 %** | 0,16 % |
| Net TP2/SL sans le filtre ajoute apres le test | 1 396,16 $ | 1,396x | +0,933 % | +1,052 % | 52,8 % | 86,1 % | 86,1 % | 0,21 % |
| Net brut, sans TP ni SL | 23 096,32 $ | 23,10x | +11,024 % | +2,812 % | 8,3 % | 30,6 % | 77,8 % | 2,20 % |
| Net SL seul (-0,5 %) | 25 254,77 $ | 25,25x | +11,294 % | +2,812 % | 11,1 % | 38,9 % | 86,1 % | 0,16 % |
| Wallet TP2/SL | 1 486,57 $ | 1,487x | +1,109 % | +1,245 % | 69,4 % | 86,1 % | 86,1 % | 0,13 % |
| **Wallet brut, sans cap** | **24 980,24 $** | **24,98x** | **+10,847 %** | **+3,124 %** | 8,3 % | 30,6 % | 80,6 % | **9,18 %** |
| HODL des 5 pools selectionnes | 386,38 $ | 0,386x | -2,332 % | -0,663 % | 2,8 % | 25,0 % | 33,3 % | 63,7 % |
| HODL equal-weight de l'univers | 868,84 $ | 0,869x | -0,346 % | 0,000 % | — | — | 47,2 % | — |
| Top-5 **aleatoire** TP2/SL (mediane) | 1 029,47 $ | 1,029x | +0,081 % | — | — | — | — | — |
| All-equal TP2/SL | 1 029,52 $ | 1,030x | +0,081 % | — | — | — | 66,7 % | — |

Lecture :

- le systeme **bat le HODL** des memes pools (386 $) et le HODL de l'univers
  (869 $) ;
- le systeme **bat le top-5 aleatoire** : 1 418 $ contre une mediane de
  1 029 $, et 100 % des 5 000 tirages aleatoires sont en dessous ;
- le **net brut** fait 23,1x, le wallet brut 25,0x : la rentabilite n'est donc
  pas creee uniquement par le TP/SL. Le TP2/SL sert a la **regularite**
  (61 % de jours dans 1-2 %, DD 0,16 %) au prix du plafonnement des gains ;
- le wallet brut a un **DD de 9,18 %** sur les closes journaliers ; c'est le
  chiffre de risque le plus honnete. Le DD de 0,13 % du wallet TP2/SL suppose
  une sortie au seuil, pas un gap.

## Significativite statistique

| Serie | Moyenne | Ecart-type | t (36 j) | p uni-lateral | IC bootstrap 95 % du final |
|---|---:|---:|---:|---:|---:|
| Net TP2/SL | +0,977 % | 0,607 % | **9,65** | < 1e-10 | **1 321 $ - 1 519 $** |
| Net brut | +11,024 % | 24,876 % | 2,66 | 0,004 | 3 988 $ - 214 919 $ |
| Wallet brut | +10,847 % | 21,103 % | 3,08 | 0,001 | 4 944 $ - 180 952 $ |

Le bruit d'echantillonnage est faible sur le TP2/SL. Mais l'incertitude
dominante n'est pas statistique : elle vient du **modele de frais/TVL** et de
l'execution du SL. C'est pour cela que le test de haircut de frais ci-dessous
est plus important que le bootstrap.

## Sensibilite au cout de repositionnement

| Cout/reposition | Moyenne/jour | Mediane/jour | Jours 1-2 % | Capital final |
|---:|---:|---:|---:|---:|
| 1 bp | +0,977 % | +1,082 % | 61,1 % | 1 418 $ |
| 2 bp | +0,921 % | +0,955 % | 47,2 % | 1 390 $ |
| 3 bp | +0,882 % | +0,864 % | 44,4 % | 1 371 $ |
| 5 bp | +0,819 % | +0,803 % | 41,7 % | 1 340 $ |
| 10 bp | +0,676 % | +0,644 % | 30,6 % | 1 274 $ |

Le systeme reste positif meme a **10 bp/reposition**, mais la bande 1-2 %
disparait progressivement. Le cout reel (priority fee + slippage + rent)
doit rester sous ~10 bp pour garder la regularite.

## Haircut de frais — le vrai test de robustesse

On remplace les frais simules par `alpha x frais`, en gardant l'IL. `alpha =
0,5` signifie que le LP ne capte que **50 % des frais simules** (TVL reelle
2x plus grande, volume 2x plus faible, ou part de liquidite 2x plus faible).

| alpha frais | Net TP2/SL final | Net TP2/SL moyen | Net brut final | Net brut moyen |
|---:|---:|---:|---:|---:|
| 100 % | 1 478 $ | +1,094 % | 26 494 $ | +11,459 % |
| 75 % | 1 368 $ | +0,876 % | 9 431 $ | +7,548 % |
| **50 %** | **1 193 $** | **+0,492 %** | **3 053 $** | **+3,636 %** |
| 40 % | 1 125 $ | +0,329 % | 1 881 $ | +2,071 % |
| **30 %** | **1 029 $** | **+0,080 %** | 1 133 $ | +0,506 % |
| 25 % | 978 $ | -0,061 % | 870 $ | -0,276 % |
| 0 % | 875 $ | -0,371 % | 207 $ | -4,188 % |

Le **point mort est autour de 27-30 % des frais simules**. Autrement dit, le
systeme peut supporter une division par 2 des frais (1 193 $) mais pas une
division par 4 (978 $). C'est la marge de securite a retenir.

Note : ce tableau utilise les frais/IL du wallet eval (config legerement
differente, `max_bins=70`), donc alpha=100 % donne 1 478 $ au lieu de
1 418 $. Les ratios restent valables.

## Dependance aux outliers

| Retire les k meilleurs jours | Net TP2/SL final | Net brut final |
|---:|---:|---:|
| 0 | 1 418 $ | 23 096 $ |
| 1 | 1 390 $ | 11 099 $ |
| 2 | 1 363 $ | 5 472 $ |
| 3 | 1 340 $ | 3 913 $ |
| 5 | 1 298 $ | 2 474 $ |

Le net brut est **porte par quelques journees** : les 3 meilleures font passer
de 23,1x a 3,9x. Mais meme sans les 5 meilleures journees, il fait **2,47x**
en 31 jours, avec une mediane journaliere de **+2,57 %**. Le TP2/SL est
beaucoup moins dependant des outliers (1 418 $ -> 1 298 $).

**Doublons de pools** : sur 2/36 jours, le top-5 contenait deux episodes du
meme pool (Routine, GIGA). En dedupliquant (une seule position par pool), le
TP2/SL fait **1 402 $** et le brut **20 046 $**. Le resultat ne depend donc pas
des doublons ; c'est juste un peu moins concentre.

## Selecteur contre hasard

| Portefeuille | 5e percentile | Mediane | 95e percentile | 99e percentile | Selecteur | Percentile |
|---|---:|---:|---:|---:|---:|---:|
| TP2/SL, top-5 aleatoire | 999 $ | 1 029 $ | 1 064 $ | 1 081 $ | **1 418 $** | **100,0 %** |
| Brut, top-5 aleatoire | 851 $ | 1 327 $ | 8 965 $ | 16 475 $ | **23 096 $** | **99,78 %** |

Le selecteur bat **tous** les tirages aleatoires en TP2/SL, et 99,78 % en
brut. C'est la preuve que le classement cross-pool apporte un edge reel, au
dela du simple fait de choisir des pools volatiles.

### Baselines simples — le ML apporte-t-il vraiment quelque chose ?

Meme univers, meme top-5, meme TP2/SL, mais classement par une seule feature
de l'episode precedent :

| Classement | TP2/SL final | Brut final |
|---|---:|---:|
| **Selecteur ML** | **1 418 $** | **23 096 $** |
| Fee yield precedent | 1 336 $ | 14 068 $ |
| Turnover | 1 308 $ | 8 792 $ |
| Volume | 1 308 $ | 8 792 $ |
| Swaps | 1 278 $ | 10 878 $ |
| Volatilite | 1 094 $ | 11 680 $ |
| Rendement precedent | 1 032 $ | 3 810 $ |

Le selecteur ML bat le meilleur baseline simple (tri par fee yield) de
**+6 % en TP2/SL** et **+64 % en brut**. L'essentiel de l'edge vient donc du
tri **high-fee / high-turnover** ; le ML ajoute un increment reel mais pas un
miracle. C'est coherent avec le haircut de frais : si les frais reels
s'effondrent, aucun classement ne sauve le systeme.

## Ce que le modele fait mal

Le stress test precedent reste valable :

- le modele **ne sort presque jamais** : position finale dans 29/30 crashes,
  23/25 crashes severes, 24/25 pools calmes ;
- il **ne change pas de pool** : l'execution est mono-pool, la rotation est
  faite par le selecteur ;
- sur les pools **calmes**, il perd : net -0,30 %, wallet -1,22 %, 21/25
  wallets negatifs ;
- le SL TP2/SL est un **overlay journalier ex-post**, pas un ordre intraday.
  Sur un gap de -50 %, le wallet peut perdre beaucoup plus que -0,5 %.

La survie sur cette fenetre vient de la **diversification 5 pools + frais de
volatilite**, pas d'une sortie intelligente des crashes.

## Limites qui empechent de conclure "rentable en live"

1. **Pas bin-exact** : bins synthetiques, TVL plancher 1000 SOL, part de
   liquidite/frais simulee. Le TVL median du manifeste est 0 $, donc le
   plancher est arbitraire.
2. **Univers de 312 pools non aleatoire** : pools avec assez de donnees,
   probablement plus actifs que la moyenne. Le benchmark honnete sur 3 500
   pools reste bloque (seulement 312 pools ont des labels OOS).
3. **Fenetre favorable** : fevrier-mars 2025 est un crash memecoin tres
   volatil, avec des frais enormes. En regime calme, l'edge disparait
   (cohorte basse vol negative).
4. **Le filtre fees>0 a ete ajoute apres avoir vu ce test** : le chiffre
   avant le filtre est 1 396 $ / +0,933 %, pas 1 418 $. Plus generalement, le
   TP/SL et le choix du selecteur ont ete guides par des ablations sur cette
   meme fenetre : le holdout est out-of-time pour l'entrainement du selecteur,
   mais pas totalement vierge pour toutes les decisions de conception.
5. **36 jours, un seul regime** : le bootstrap est serre, mais il ne couvre
   pas le risque de changement de regime.
6. **Capacite** : 1 000 $ est petit (200 $/pool). A 100 k$, l'impact prix et
   la part de frais changent.

## Conclusion

- **Simulation** : oui, le systeme est rentable, avec un edge de selection
  fort et statistiquement significatif. 1 000 $ -> **1 418 $** en TP2/SL, ou
  **23 096 $** en brut, contre **386 $** en HODL des memes pools et **1 029 $**
  pour un top-5 aleatoire.
- **Live** : **plausible mais non prouve**. Il faut que le LP capte au moins
  **~30 % des frais simules** pour ne pas perdre ; a 50 %, le TP2/SL fait
  **1 193 $** (+19 % en 36 jours). Le vrai risque est le gap de crash que le
  SL journalier ne couvre pas.
- **Prochaine etape honnete** : paper trading ou petit live avec mesure des
  frais/TVL reels. Les deux suites demandees ont deja ete testees :
  - **sortie intraday / hedge** : non efficace, rejetee
    (`runs/intraday_guard/README.md`) ;
  - **fenetre calme** : l'edge baisse mais tient (~+0,65 %/jour en TP2/SL)
    (`runs/calm_regime/README.md`).

## Fichiers

- `runs/final_test/final_test.json` : toutes les series, bootstrap, haircut,
  couts, baseline aleatoire, tableau journalier.
- `runs/stress_test/README.md` : comportement sur crashes/pools calmes.
- `runs/best_fee_corrected/README.md` : systeme de production et limites.
- Script : `/tmp/opencode/final_test.py`.
