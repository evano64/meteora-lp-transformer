# Stress test robustesse — cohortes defavorables

## Cohortes 5 319 pool-jours

| Cohorte | n | Net moyen | Mediane | > 0 | CVaR 5 % |
|---|---:|---:|---:|---:|---:|
| Toutes | 5 319 | +14,62 % | −0,16 % | 34,3 % | −11,98 % |
| Crash token | 751 | +104,27 % | +0,31 % | 51,8 % | −22,15 % |
| Crash severe | 117 | +156,61 % | +15,53 % | 76,9 % | −11,58 % |
| Pump | 194 | +226,06 % | +0,17 % | 51,5 % | −76,08 % |
| Haute vol | 266 | +280,77 % | +8,54 % | 69,5 % | −63,64 % |

Le net hedged est **positif** sur les crashes (frais > IL), mais le wallet peut
perdre. C'est le biais de metrique deja documente.

## Comportement execution (echantillon)

| Cohorte | n | Net moyen/med | Wallet moyen/med | Wallet<0 | Position finale | Withdraws | Repos. | Pos. frac | Uptime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crash | 30 | +18,06 / +0,13 | +26,25 / +4,01 | 8/30 | **29/30** | 7,0 | 84 | 0,97 | 0,72 |
| Crash severe | 25 | +90,41 / +9,45 | +74,15 / +1,73 | 11/25 | **23/25** | 13,4 | 97 | 0,95 | 0,71 |
| Pump | 25 | +13,59 / −0,68 | +28,73 / +11,39 | 0/25 | 25/25 | 2,6 | 95 | 0,99 | 0,78 |
| Haute vol | 25 | +889 / +158 | +1108 / +218 | 2/25 | 23/25 | 13,3 | 83 | 0,94 | 0,78 |
| **Basse vol** | 25 | **−0,30 / −0,00** | **−1,22 / −0,00** | **21/25** | **24/25** | 1,0 | 19 | 0,96 | 0,92 |

Le modele **ne sort presque jamais** : position finale dans 29/30 crashes,
23/25 crashes severes, 24/25 pools calmes. Il retire parfois (`withdraw_total`)
mais rouvre ; il ne change pas de pool (mono-pool).

La vraie lacune est le **pool calme qui ne rapporte pas** : net −0,30 %,
wallet −1,22 %, 21/25 wallets negatifs, et le modele reste 96 % du temps
positionne avec seulement 1 withdraw.

## Selecteur cross-pool

- Rotation moyenne : **55 %** de pools changes par jour.
- Pools crash selectionnes : **18,5 %** (all) / **15,6 %** (late), contre
  **12,9 % / 6,9 %** dans l'univers. Le selecteur **sur-selectionne les crashes**
  parce que les labels net les recompensent.
- Crash filter p<=0,6 : crash selectionne 5,0 %, mean +0,812 %, 1-2 38,9 %,
  DD 0,03 % ; net plus bas mais tail reduit.

## Amelioration appliquee : filtre fees>0

Le selecteur exclut maintenant les pools dont l'episode precedent n'a **aucune
fee** (feature `fee_yield > 0`). Effet strict late :

| Selecteur | Mean | Mediane | 1-2 % | 0-3 % | DD |
|---|---:|---:|---:|---:|---:|
| sans filtre | +0,933 % | +1,052 % | 52,8 % | 86,1 % | 0,21 % |
| **fees>0** | **+0,977 %** | **+1,082 %** | **61,1 %** | 86,1 % | **0,16 %** |

Same-day : mean +1,117 -> +1,102, 1-2 62,7 -> **64,4 %**, DD 0,40 inchangé.
Le filtre evite les pools morts/calmes et ameliore fortement la regularite et
le DD. La page 8085 utilise ce filtre.

## Conclusion

- Oui, le modele **se retire partiellement** mais **ne sort pas** et ne change
  pas de pool ; il tient les crashes et les pools calmes.
- Le selecteur tourne (55 %/jour) mais sur-selectionne les crashes a cause du
  net ; un filtre crash reduit le tail au prix du rendement.
- Le filtre **fees>0** corrige la lacune "pool qui ne rapporte pas" : +0,977 %
  strict, 61,1 % de jours 1-2 %, DD 0,16 %.
- Pour les crashes wallet, il faut un hedge/sortie intraday ; le filtre
  pool-jour ne suffit pas.
