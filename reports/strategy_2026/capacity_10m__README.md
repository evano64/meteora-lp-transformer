# Capacite 10M — le selecteur hierarchique sur-apprend-il ?

Test de scaling du **selecteur hierarchique 800k** (CNN 288 bougies + attention
cross-pool) vers **2,6M / 5,2M / 11M** parametres, sur les memes donnees et le
meme split strict que l'ablation 800k.

## Protocole

- Memes 63 features resumees + 288 bougies par pool.
- Meme split : **71 jours train**, 13 jours validation, **36 jours test late**
  (cut 2025-02-14).
- Early stopping sur la validation (top-5 mean + 0,5 x 1-2), test evalue
  **une seule fois** au meilleur checkpoint de validation.
- Meme loss : Huber + 0,5 BCE target + 0,5 BCE danger - 0,15 ranking.
- AdamW, lr 4e-4, weight decay 3e-3, dropout 0,20, 100 epochs.
- Le modele 11M-reg teste dropout 0,35 + weight decay 1e-2.

Le cache de donnees est dans `/tmp/opencode/hier_cache.pkl` (122 Mo) ; les
checkpoints et courbes sont dans `runs/capacity_10m/`.

## Resultats — top-5 strict late

| Modele | Params | Best epoch | Train top5 | Val top5 | **Test top5** | Test median | Test 1-2 % | Multiple | Test DD | Final train/val loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MLP v2** | **5 571** | — | — | — | **+0,933 %** | **+1,052 %** | **52,8 %** | **1,396x** | **0,21 %** | — |
| Hier 729k | 729 411 | 14 | +1,627 % | +1,498 % | +0,875 % | +0,926 % | 44,4 % | 1,368x | 0,026 % | 0,352 / 1,256 |
| Hier 2,6M | 2 578 819 | 4 | +1,350 % | +1,453 % | +0,867 % | +0,960 % | 50,0 % | 1,364x | 0,026 % | 0,294 / 1,326 |
| Hier 5,2M | 5 231 939 | 6 | +1,412 % | +1,515 % | +0,877 % | +1,028 % | 52,8 % | 1,369x | 0,026 % | 0,361 / 1,202 |
| Hier 11M | 11 053 827 | 14 | +1,524 % | +1,484 % | **+0,908 %** | +0,889 % | 44,4 % | 1,384x | 0,512 % | 0,528 / 1,019 |
| Hier 11M-reg | 11 053 827 | 6 | +1,411 % | +1,426 % | +0,890 % | +0,861 % | 44,4 % | 1,375x | 0,026 % | 0,719 / 0,876 |

Le 11M-reg (dropout 0,35, weight decay 1e-2, 60 epochs) reduit fortement le
DD (0,026 % contre 0,512 % pour le 11M non regularise) mais son test reste
**+0,890 %**, sous le MLP 5,6k. La regularisation soigne le tail, pas le
rendement.

Le **MLP v2 5,6k** reste le meilleur sur le test strict : +0,933 %, 52,8 % de
jours 1-2 %, 1,396x, DD 0,21 %. Le 11M fait +0,908 % mais avec 44,4 % de
jours 1-2 % et un DD de 0,51 % : moins regulier et plus risque. Le 11M-reg
fait +0,890 % avec 44,4 % de jours 1-2 % et un DD de 0,026 % : plus propre,
mais toujours sous le MLP.

## Taille des donnees — le vrai confondant

Les modeles hierarchiques sont entraines sur **71 jours x ~45 pools = ~3 200
pool-jours** (le split strict). Le MLP v2 de production dispose de **26 255
pool-jours** (jusqu'a 24 episodes/pool, 5-fold), et le strict d'environ 18 000.
Le 10M est donc teste **a donnees constantes**, pas a armes egales : il a 5 a
8 fois moins de donnees que le MLP.

C'est coherent avec le resultat : le 10M ameliore le 729k (0,875 -> 0,908)
mais reste sous le MLP (0,933), qui a beaucoup plus de donnees. Le 10M
n'est pas inutile ; il est **limite par les donnees**. C'est pour cela que la
suite du plan (routeur 1 h, retrain 2026, plus de pools) est plus prometteuse
qu'un 10M sur 3 200 pool-jours.

## Diagnostic de surapprentissage

| Modele | Meilleur train top5 | Test top5 | Gap train-test | Best epoch | Final train loss | Final val loss | Val loss au best |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hier 729k | +1,627 % | +0,875 % | **0,752** | 14 | 0,352 | 1,256 | 0,837 |
| Hier 2,6M | +1,350 % | +0,867 % | 0,483 | 4 | 0,294 | 1,326 | 0,950 |
| Hier 5,2M | +1,412 % | +0,877 % | 0,535 | 6 | 0,361 | 1,202 | 0,957 |
| Hier 11M | +1,524 % | +0,908 % | 0,616 | 14 | 0,528 | 1,019 | 0,870 |
| Hier 11M-reg | +1,411 % | +0,890 % | 0,521 | 6 | 0,719 | 0,876 | 0,895 |

Trois signatures claires :

1. **Le best epoch est tres tot** (4-14 sur 100). Apres, la train loss continue
   de baisser (0,29-0,53) pendant que la val loss remonte (1,0-1,33).
2. **Le train top5 est 1,35-1,63** contre 0,87-0,91 en test : le modele
   memorise les jours de train. Le checkpoint 729k existant est encore plus
   overfit : train 1,782 / test 0,670.
3. **La validation sature** : tous les modeles font val top5 ~1,45-1,52, quel
   que soit le nombre de parametres. La capacite n'ameliore pas la validation ;
   elle ne fait que reduire la train loss.

Le 11M est le moins overfit en **loss** (train 0,528 / val 1,019) mais il est
aussi **sous-entraine** (train top5 1,52, plus bas que le 729k 1,63) : il n'a
pas assez de donnees/optimisation pour utiliser ses 11M parametres. Son test
+0,908 est le meilleur des hierarchiques, mais reste sous le MLP 5,6k et avec
un DD 20x plus eleve. Le 11M-reg est le plus propre en loss (0,719 / 0,876)
mais son test +0,890 confirme que la capacite ne paie pas.

## Verdict

- **Oui, le 10M sur-apprend** : train/val loss divergent, train top5 >> test,
  best epoch tres tot, validation saturee.
- **Non, le 10M n'est pas meilleur** : +0,908 % test (11M non regularise) ou
  +0,890 % (11M-reg) contre +0,933 % pour le MLP 5,6k. Le 11M-reg a un DD
  0,026 % mais seulement 44,4 % de jours 1-2 % ; le MLP fait 52,8 % et
  0,21 % de DD.
- **Le goulot n'est pas la capacite** : 5,6k -> 729k -> 2,6M -> 5,2M -> 11M
  donne une courbe plate (0,87-0,91 %). Il faut plus de **donnees/labels**
  (pools 2026, 5 min, multi-pool) ou de meilleures features, pas plus de
  parametres.
- **Le MLP 5,6k reste le modele de production.** Le 10M ne justifie pas le
  cout de calcul ni le risque de sur-apprentissage.

## Ce que ca change pour la suite

- Ne pas partir sur un modele global 10M+ avant d'avoir **10x plus de labels
  multi-pool 5 min**. Le test 10M confirme que la capacite seule ne paie pas.
- Le routeur 1 h + executeur reste la bonne prochaine etape : il ajoute de
  l'information (etat live, cross-pool) au lieu d'ajouter des parametres.
- Si on veut quand meme un gros modele, il faut :
  - plus de donnees (pools 2026, 100-200 pools x 30-60 jours) ;
  - une regularisation forte (dropout 0,35-0,5, weight decay 1e-2) ;
  - un early stopping sur un val plus grand (13 jours est trop petit) ;
  - une metrique de selection wallet, pas seulement net.

## Fichiers

- `runs/capacity_10m/results.json` : metrics + courbes des 729k/2,6M/5,2M/11M.
- `runs/capacity_10m/model_*.pt` : checkpoints.
- `/tmp/opencode/train_hier_capacity.py` : script de scaling.
- `/tmp/opencode/hier_cache.pkl` : cache features/bougies.
