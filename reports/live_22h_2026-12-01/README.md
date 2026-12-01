# Live test — 22 h sur MASK-SOL (30/11 → 01/12/2026)

## Résumé

| Élément | Valeur |
|---|---:|
| Wallet | `H9q8WDn4rdx9mZgiVMPmn5Sb1F7QEYTgWrtjAZf6xTaF` |
| Pool | `D1rDVEp78cvBctREKZmpLdRnPNe3Ufmgq6ZjMYye9kmq` (MASK-SOL) |
| Position | `AEgy7eHarh6utcjGqJiVzSkUz3nkrGQC92hqfpmQyJyW` |
| Ouverture | **2026-11-30 19:21:08 UTC** |
| Fermeture | **2026-12-01 17:32:21 UTC** |
| Durée | **22 h 11 min** |
| Equity départ | **0,749869077 SOL** |
| Cash final | **0,778324533 SOL** |
| PnL total | **+3,7947 %** (+0,028455456 SOL) |
| Fees brutes claimées | **0,020633 SOL** (**+2,7515 %**) |
| Part des fees dans le PnL | **72,51 %** |
| Claims | **29** |
| Drawdown max monitor | **−3,0 %** (19:28 UTC) |
| SL 5 % | jamais déclenché |
| Position finale | **0 MASK / 0,567 SOL** dans le pool |
| Wallet final | **0,778324533 SOL, 0 MASK** |

Le solde final inclut le rent rendu. Le pic affiché **+5,9 %** par le monitor était
surestimé : le monitor utilisait **0,057 SOL de rent** alors que le rent réel
rendu était **~0,0419 SOL**. Le vrai résultat est le cash final : **+3,79 %**.

## Setup

- VPS Hetzner, service d'inférence paper horaire + monitor SL 5 % + fee harvester.
- Stratégie live-lite : **1 pool, range 35 % centré, 1 h, no TP, SL 5 % wallet**.
- Claims toutes les 10 min, swap MASK→SOL au-dessus de 0,005 SOL.
- Aucun exécuteur de reposition/rotation en live : la position est statique,
  le monitor ne fait que le SL, le harvester ne fait que claim.

## Chronologie

- **30/11 18:57** : signal paper, MASK-SOL score 0,474 (top).
- **19:21** : swap 0,28 SOL → 1 909,041502 MASK, ouverture range −109 → −90.
- **19:28** : prix 0,0001327, position −4,6 %, wallet −3,0 %.
- **19:37 → 08:00** : 28 claims de fees ; le plus gros à 20:00 (0,004845 SOL).
- **30/11 23:57** : le prix dépasse la borne haute −90 ; la position devient
  100 % SOL, hors range.
- **01/12 00:23** : le signal paper passe à **mihao-SOL** (0,454), MASK #3.
  Aucun exécuteur live : la position reste MASK/sol.
- **01/12 11:10** : dernier claim (0,000920 SOL).
- **01/12 17:32** : fermeture manuelle, 3 transactions (remove/claim/close).
- **01/12 17:32** : wallet 0,778324533 SOL, 0 MASK.

## Fees

- **29 claims**, total **44,969891 MASK + 0,013569424 SOL**.
- Valeur brute au moment des claims : **0,020633 SOL**.
- Après taxe de transfert MASK (3 %) et swaps : **~0,0218 SOL net**.
- Le détail complet avec signatures est dans `fees.csv`.
- Les fees représentent **72,5 %** du gain total ; le reste (~+1,04 %) est la
  conversion du range et le prix, net des coûts d'entrée.

## Preuves on-chain

| Événement | Signature / compte | Lien |
|---|---|---|
| Wallet | `H9q8WDn4rdx9mZgiVMPmn5Sb1F7QEYTgWrtjAZf6xTaF` | https://solscan.io/account/H9q8WDn4rdx9mZgiVMPmn5Sb1F7QEYTgWrtjAZf6xTaF |
| Pool | `D1rDVEp78cvBctREKZmpLdRnPNe3Ufmgq6ZjMYye9kmq` | https://solscan.io/account/D1rDVEp78cvBctREKZmpLdRnPNe3Ufmgq6ZjMYye9kmq |
| Position | `AEgy7eHarh6utcjGqJiVzSkUz3nkrGQC92hqfpmQyJyW` | https://solscan.io/account/AEgy7eHarh6utcjGqJiVzSkUz3nkrGQC92hqfpmQyJyW |
| Swap SOL→MASK | `5viTjzDvNfY4oyGZCzq85zrJteZY8fjLrpqPGREeCoQHptZ4DQAQsWB6N2zo8oZNCMWxoEWJsRhTCsWTJNwBZ1qD` | https://solscan.io/tx/5viTjzDvNfY4oyGZCzq85zrJteZY8fjLrpqPGREeCoQHptZ4DQAQsWB6N2zo8oZNCMWxoEWJsRhTCsWTJNwBZ1qD |
| Open position | `3S19RdnPipm2RUEtWcAr93exJrWeXYzi5Fj4BvVPN1TmX7nbxB3q2NJzjYoaL3thnaM2KmuRpycAm7YzwqhCNnCw` | https://solscan.io/tx/3S19RdnPipm2RUEtWcAr93exJrWeXYzi5Fj4BvVPN1TmX7nbxB3q2NJzjYoaL3thnaM2KmuRpycAm7YzwqhCNnCw |
| Close 1/3 | `5YgCqzwTGKvSdamjT4iZ8wt7rtXse7WomnWk2Lkxw73nYEYmgaDkMkt7L3cHtm35PURFvits4NqjWzzaruUHdCVc` | https://solscan.io/tx/5YgCqzwTGKvSdamjT4iZ8wt7rtXse7WomnWk2Lkxw73nYEYmgaDkMkt7L3cHtm35PURFvits4NqjWzzaruUHdCVc |
| Close 2/3 | `5YjBWSB4rhiaRW1CU4bj7EK2UdQ6PrEsqCz3LPurnhoLk13Jqv4TqC4jmMV2wmnqaPwpBzf9nM1S8yJS6RcK1Utg` | https://solscan.io/tx/5YjBWSB4rhiaRW1CU4bj7EK2UdQ6PrEsqCz3LPurnhoLk13Jqv4TqC4jmMV2wmnqaPwpBzf9nM1S8yJS6RcK1Utg |
| Close 3/3 | `2q64ktwLDMGTX7QeHvG5tZhttJgYb9DeffModqnWm9iEKYh9RTdEN2Kr4EcLnGjJy1pSw74z7fvP7gsiJ8Xfhh8u` | https://solscan.io/tx/2q64ktwLDMGTX7QeHvG5tZhttJgYb9DeffModqnWm9iEKYh9RTdEN2Kr4EcLnGjJy1pSw74z7fvP7gsiJ8Xfhh8u |
| Gros claim 20:00 | `2KpWfMafLa2uWoKsPFxBUvQYLo4gonCPqghcZcFBGi4VsCY7CAUj1AkEUQHRXL2QCpb3p8mTh5QmTEAnQ2gdvE3R` | https://solscan.io/tx/2KpWfMafLa2uWoKsPFxBUvQYLo4gonCPqghcZcFBGi4VsCY7CAUj1AkEUQHRXL2QCpb3p8mTh5QmTEAnQ2gdvE3R |

Le CSV `fees.csv` contient les 29 claims avec signature et lien Solscan.

## Ce qui a marché

- Exécution open/close/claim/swap : **propre, aucune transaction échouée**.
- SL 5 % : jamais déclenché, drawdown max **−3,0 %**.
- Le range a converti le MASK en SOL quand le prix est monté : la position a fini
  100 % SOL, sans risque token.
- Fees : **~2,75 %** en 22 h, soit **72,5 %** du gain.

## Ce qui n'a pas marché

- Sélecteur : MASK choisi après un pump (+29 % sur 24 h), avec **3 % de taxe**
  et profil launchpad.
- Signal **24 min** entre 18:57 et l'open ; prix déjà −24 %.
- **Aucun exécuteur de reposition** : sorti du range à 23:57, la position est
  restée inactive ~17 h.
- Signal paper passé à **mihao** à 00:23, mais live non réalloué.
- Un seul pool : concentration ; le +3,79 % doit beaucoup au rebond + fees.
- Monitor : rent 0,057 au lieu de 0,0419 → pic surestimé.

## Suites

- Génération d'un dataset synthétique 500 Go + réel 4,4 Go.
- Agent 5 min bout en bout (keep/reposition/switch/withdraw), 1,5 M params.
- 7 lots de test réels réservés : extreme / normal / stable / 4 mixed.
- SL 5 % conservé comme couche dure ; pas de TP.

## Fichiers

- `fees.csv` : 29 claims, signatures et liens.
- `transactions.json` : adresses et transactions clés.
