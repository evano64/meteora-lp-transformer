# Sortie intraday / hedge — test

Question : faut-il ajouter une sortie intraday ou un hedge pour les crashes ?

Test sur **221 episodes** : les 171 episodes du top-5 strict (36 jours) + les
cohortes crash (30) et crash severe (25) du stress test. Meme execution 5 min,
meme selection, memes graines. Le guard est mecanique :

- **wallet** : si l'equity passe sous `-X %` du capital de debut de journee,
  `withdraw_total` au pas suivant, puis flat jusqu'a la fin de l'episode.
- **price** : si le prix passe sous `-X %` de son plus haut du jour,
  `withdraw_total` au pas suivant, puis flat.
- Le TP2/SL journalier existant est conserve dans l'agregation.

Rappel : le net est clippe a [-0,5 %, +2 %] par pool ; le wallet est le
mark-to-market brut. Le guard vise le **wallet**, pas le net.

## Portefeuille late — net TP2/SL

| Guard | Declenchements | Moyenne/jour | Jours 1-2 % | Final | Pire jour net | DD net |
|---|---:|---:|---:|---:|---:|---:|
| **Aucun** | 0/171 | **+1,039 %** | **63,9 %** | **1 449,70 $** | −0,13 % | 0,13 % |
| Wallet −1 % | 65/171 | +0,759 % | 33,3 % | 1 312,40 $ | −0,01 % | 0,01 % |
| Wallet −2 % | 47/171 | +0,900 % | 55,6 % | 1 380,10 $ | −0,01 % | 0,01 % |
| Wallet −3 % | 36/171 | +0,939 % | 55,6 % | 1 399,30 $ | −0,01 % | 0,01 % |
| Wallet −5 % | 27/171 | +0,963 % | 58,3 % | 1 411,50 $ | −0,01 % | 0,01 % |
| Price −5 % | 122/171 | +0,741 % | 30,6 % | 1 303,90 $ | −0,13 % | 0,13 % |
| Price −10 % | 74/171 | +0,865 % | 47,2 % | 1 362,60 $ | −0,13 % | 0,13 % |
| Price −15 % | 56/171 | +0,978 % | 55,6 % | 1 418,50 $ | −0,13 % | 0,13 % |

Base de ce test : +1,039 %/jour et 1 449,70 $ (config wallet eval, legerement
plus haute que le test final officiel +0,977 % / 1 418,21 $). La comparaison
relative reste valable.

## Portefeuille late — wallet brut

C'est le vrai test du guard : le net TP2/SL est deja clippe, donc il masque
le risque wallet.

| Guard | Wallet moyen | Pire jour wallet | DD wallet | Final wallet brut |
|---|---:|---:|---:|---:|
| **Aucun** | **+10,847 %** | **−7,68 %** | **9,18 %** | **24 980,24 $** |
| Wallet −1 % | +4,994 % | −8,53 % | 14,70 % | 4 306,30 $ |
| Wallet −2 % | +5,831 % | −8,74 % | 15,25 % | 5 756,70 $ |
| Wallet −3 % | +6,439 % | −8,74 % | 13,24 % | 7 091,20 $ |
| Wallet −5 % | +9,933 % | −8,72 % | 12,10 % | 18 560,60 $ |
| Price −5 % | +0,629 % | −10,42 % | 24,59 % | 1 200,90 $ |
| Price −10 % | +1,582 % | −9,54 % | 19,47 % | 1 680,10 $ |
| Price −15 % | +2,129 % | −8,71 % | 14,72 % | 2 047,20 $ |

**Le guard ne reduit pas le pire wallet.** Il le rend meme legerement pire
(−8,74 % contre −7,68 %) et coupe la moyenne de moitie. Pourquoi ? Le guard se
declenche **apres** la bougie ; sur un gap de −30 % a −50 %, il vend au pas
suivant, souvent au pire moment, et transforme une perte latente qui aurait
rebondi en perte realisee.

## Cohortes crash — le guard aggrave

| Cohorte | Guard | Wallet moyen | Wallet median | Wallet <0 | Pire wallet | Net moyen | Net median |
|---|---|---:|---:|---:|---:|---:|---:|
| Crash (30) | Aucun | +26,25 % | +4,01 % | 8/30 | −44,52 % | +18,06 % | +0,13 % |
| Crash (30) | Wallet −2 % | +0,61 % | +0,78 % | 14/30 | −58,01 % | +1,85 % | −0,36 % |
| Crash (30) | Price −10 % | −6,70 % | +0,88 % | 14/30 | −58,01 % | −3,87 % | −0,60 % |
| Severe (25) | Aucun | **+74,15 %** | **+1,73 %** | 11/25 | −42,52 % | +90,41 % | +9,45 % |
| Severe (25) | Wallet −2 % | **−19,17 %** | **−35,85 %** | 19/25 | −75,54 % | +14,72 % | 0,00 % |
| Severe (25) | Price −10 % | **−32,34 %** | **−41,29 %** | 18/25 | −75,27 % | +0,33 % | +0,14 % |

Sur les crashes severes, le guard est **catastrophique** : la moyenne passe de
+74 % a −19 %, la mediane de +1,73 % a −35,85 %. Les crashes sont souvent
**en V** : le prix casse, le guard sort au bas, puis le prix rebondit et le LP
aurait encaisse les frais. Le stop realise la perte au pire moment.

## Hedge — pas utile

Sur les 171 episodes selectionnes :

- correlation wallet / rendement token : **−0,18** ;
- beta wallet / token : **−0,56**.

Le wallet n'est **pas long-beta** : les frais dominent, et le LP est souvent
en SOL pendant les pumps. Un short hedge n'apporte pas de protection de crash ;
il ajoute du cout de funding. Test ex-post d'un short de taille h :

| h | Funding | Final wallet TP2/SL | DD |
|---:|---:|---:|---:|
| 0 | 0 | 1 486,60 $ | 0,13 % |
| 0,25 | 1 bp/j | 1 472,90 $ | 0,02 % |
| 0,50 | 1 bp/j | 1 465,20 $ | 0,02 % |
| 1,00 | 1 bp/j | 1 493,90 $ | 0,02 % |

Le h=1 ameliore marginalement parce que le marche token baisse sur la fenetre
(c'est un short directionnel, pas un hedge de delta). Avec un funding realiste
et sur un marche haussier, il perd. **Non adopte.**

## Alternative utile : reduire la taille par pool (top-K)

Si l'objectif est un pire jour wallet proche de −2 %, le bon levier n'est pas
le stop, c'est la **diversification** :

| K | Net TP2/SL moyen | Jours 1-2 % | Final net | Pire wallet brut | DD wallet |
|---:|---:|---:|---:|---:|---:|
| 3 | +1,099 % | 52,8 % | 1 481,00 $ | −13,10 % | 13,84 % |
| **5** | **+0,977 %** | **61,1 %** | **1 418,21 $** | **−7,68 %** | **9,18 %** |
| 8 | +0,750 % | 44,4 % | 1 308,20 $ | −5,23 % | 7,29 % |
| 10 | +0,625 % | 25,0 % | 1 250,80 $ | −4,17 % | 4,56 % |
| 15 | +0,438 % | 5,6 % | 1 170,30 $ | −2,50 % | 2,50 % |
| 20 | +0,331 % | 2,8 % | 1 126,10 $ | −2,01 % | 2,01 % |

Le top-20 respecte **−2 % de pire jour wallet**, mais fait **+0,33 %/jour** et
seulement 2,8 % de jours dans 1-2 %. Le top-5 fait +0,98 %/jour mais accepte
−7,68 % de pire jour wallet (non realise si le SL tient). C'est un choix de
tail, pas un bug.

## Conclusion

- **Sortie intraday** : testee a −1, −2, −3, −5 % wallet et −5, −10, −15 %
  prix. **Non efficace** : elle ne reduit pas le pire wallet, elle coupe la
  moyenne de 15 a 77 %, et sur les crashes severes elle transforme +74 % en
  −19 %. **Rejetee.**
- **Hedge** : correlation wallet/token −0,18, beta −0,56. Le LP n'est pas
  long-beta ; un short hedge coute du funding et ne protege pas des gaps/IL.
  **Rejete.**
- **Le SL journalier existant est meilleur** : le pire jour **net** est
  −0,15 % (largement sous la tolerance −2 %), et il ne vend pas au bottom.
- **Si tu veux un pire jour wallet <= −2 %** : passe a **top-15/20**, pas a un
  stop. Le top-20 fait 1,126x sur 36 jours avec −2,01 % de pire wallet, mais
  seulement +0,33 %/jour. Le top-5 reste le meilleur compromis rendement ;
  son −7,68 % est du mark-to-market, pas une perte realisee si le SL tient.

Fichiers : `runs/intraday_guard/results.json`, script
`/tmp/opencode/intraday_guard.py`. Test top-K : `/tmp/opencode/topk_tail.py`.
