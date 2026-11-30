# Risque wallet vs net hedged

Le net affiche (`cum_net_pct` = fees - couts - IL) n'est pas le wallet. Sur les
312 episodes test avec le modele 5 min auto-width :

| Metrique | Moyenne | Mediane | > 0 | CVaR 5 % |
|---|---:|---:|---:|---:|
| Net hedged | +228,94 % | +0,505 % | 52,9 % | −20,08 % |
| **Wallet** | **+272,94 %** | **+3,493 %** | **62,2 %** | **−32,66 %** |
| Correlation net/wallet | 0,999 | | | |

- **146/312** episodes ont un net negatif ; **117/312** ont un wallet negatif.
- **19/312** episodes ont net > 0 mais wallet < 0.
- Sur les 5 319 pool-jours 5 min (cout 1 bp), le net median par pool est
  **−0,16 %**, 34,3 % positifs, 7,2 % < −5 %, pire −353,9 %.

Le portefeuille top-5 TP/SL cache une partie des pertes : 86,1 % de jours
positifs en strict, donc **13,9 % de jours perdants** ; pire jour −0,197 %
(les pertes par pool sont plafonnees a −0,5 %).

## Comportement sur grosses bougies baissieres

Le modele **ne sort pas** : il recentre/repositionne dans la chute. Exemples :

| Pool | Retour token | Net | Wallet | Fees | IL | Repos. | Uptime |
|---|---:|---:|---:|---:|---:|---:|---:|
| A2I-SOL | −75,5 % | −1,47 % | **−69,93 %** | 5,09 % | 6,31 % | 151 | 52 % |
| MDUDAS-SOL | −70,7 % | +20,98 % | **−60,24 %** | 46,10 % | 22,30 % | 60 | 97 % |
| Stargate-SOL | −57,5 % | −19,94 % | **−51,16 %** | 3,11 % | 22,94 % | 40 | 99 % |
| OPERATOR-SOL | −92,1 % | +25,60 % | −33,02 % | 67,69 % | 40,69 % | 129 | 31 % |
| GLP-SOL | −98,1 % | +132,90 % | −23,59 % | 244,29 % | 108,46 % | 44 | 86 % |

Le net peut etre positif (fees > IL) alors que le wallet perd 20–70 % : le
modele optimise surtout les frais/le net hedged, pas la preservation du capital.

## Crash guard teste

Regle : si le prix chute de 10 % sur 1 h, `withdraw_total` + 1 h sans rouvrir.
Resultat 312 : net moyen 150,61 % (vs 228,94), wallet moyen 169,96 % (vs
272,94), wallet CVaR −35,84 % (vs −32,66), 26 episodes net>0/wallet<0 (vs 19).
**Le guard ne protege pas le wallet** : il coupe des gagnants et ressort trop
tard. Il faut un stop/exit base sur le drawdown wallet et un signal de regime,
pas seulement une chute de prix.

## Capacite

| Modele | Parametres |
|---|---:|
| Execution PPO 5 min | 846 623 |
| Selecteur MLP v2 (par membre) | 5 571 |
| Selecteur v3 (par membre) | 8 451 |
| Selecteur hierarchique 288 bougies + cross-pool | 204 387 |

Le cross-pool n'est pas a 800k : il est a ~204k. Le MLP 5,6k le bat en strict,
donc le probleme n'est pas d'abord la capacite ; c'est la donnee (71 jours
train), la regularisation et la metrique (net vs wallet). Un modele 1–2M peut
etre teste, mais il risque de sur-apprendre sans plus de jours/pools.

## Wallet-risk PPO

Un pass PPO 5 min avec `wallet_drawdown_penalty=0.1` et
`wallet_terminal_penalty=0.5` a ete teste. Resultat 312 :

| Modele | Net CVaR | Wallet CVaR | Wallet <0 | Net>0/Wallet<0 |
|---|---:|---:|---:|---:|
| 5m best | −20,1 % | −32,7 % | 117 | 19 |
| wallet-risk best | −14,0 % | −32,2 % | 114 | 22 |
| wallet-risk final | −14,6 % | −32,2 % | 121 | 24 |

Le CVaR net s'ameliore, mais le wallet reste expose. Detail :
`runs/ppo_fee_walletrisk_5m/README.md`.

## Guards wallet testes (pires)

| Guard | Net moyen | Wallet moyen | Wallet CVaR | Wallet <0 |
|---|---:|---:|---:|---:|
| aucun | +228,9 % | +272,9 % | −32,7 % | 117 |
| drawdown 10 % / 2 h | +162,1 % | +196,6 % | −62,9 % | 151 |
| drawdown 15 % / 2 h | +181,5 % | +218,2 % | −62,1 % | 139 |
| drawdown 5 % / 1 h | +113,0 % | +109,8 % | −61,3 % | 151 |

Les guards de drawdown wallet sont contre-productifs : ils vendent au mauvais
moment et le modele re-entre. Il faut un **classifieur de crash / risque** ou un
hedge, pas un stop mecanique.

## Classifieur de crash

AUC test 0,887, mais le filtre dur du top-5 fait baisser la moyenne
(+0,933 -> +0,787) et la frequence 1-2 % (52,8 -> 38,9), meme s'il divise le DD
par 8. Voir `runs/crash_classifier/README.md`. Non adopte pour le net.
