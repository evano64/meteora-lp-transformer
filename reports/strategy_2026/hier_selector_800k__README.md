# Selecteur hierarchique ~800k — ablation de capacite

Meme architecture que `hier_selector` (CNN 288 bougies + attention cross-pool),
mais elargie :

- `d_model=192`, 8 tetes, 2 couches, FF=384, dropout 0.20 ;
- **729 411 parametres** (vs 204 387 pour la version 96d) ;
- memes donnees, meme split strict 70/30.

## Resultats late (strict out-of-time)

| Portefeuille | Moyenne | Mediane | 1-2 % | 0-3 % | DD |
|---|---:|---:|---:|---:|---:|
| 800k top-3 | +0,751 % | +0,704 % | 36,1 % | 83,3 % | 0,312 % |
| 800k top-5 | +0,670 % | +0,603 % | 33,3 % | 86,1 % | 0,070 % |
| 800k top-10 | +0,529 % | +0,520 % | 16,7 % | 83,3 % | 0,069 % |
| **204k top-5** | **+0,883 %** | **+0,948 %** | **47,2 %** | **86,1 %** | 0,420 % |
| 204k top-3 | +1,026 % | +1,167 % | 52,8 % | 86,1 % | 0,358 % |
| **MLP v2 5,6k top-5** | **+0,933 %** | **+1,052 %** | **52,8 %** | **86,1 %** | **0,209 %** |

## Verdict

**Le passage a ~800k degrade le strict** : top-5 +0,670 % vs +0,883 % pour
204k et +0,933 % pour le MLP 5,6k. La validation top-5 monte a ~+1,48 %, mais
le test late tombe a +0,67 % : c'est du **sur-apprentissage**, pas un manque de
capacite.

Conclusion : avec 71 jours train, elargir le modele ne suffit pas. Il faut plus
de donnees/regularisation, ou une metrique wallet, avant d'investir dans un
modele unique 800k multi-taches.
