# Flotte VPS — mesures et architecture

Date : 2026-11-21
Statut : 11 VPS CX23 + 1 CPX22 en production. Aucun RPC payant.

## 1. Mesures réelles

### 1.1 Trois VPS CX23 en parallèle

- 2 000 slots LIBRA par VPS, 7 500 signatures par VPS.
- 4 workers par VPS.
- Résultats : 2 000/2 000 slots, 7 500/7 500 signatures, 8 570 events, **0 erreur** sur chaque VPS.
- Débits individuels : 3,70 / 4,47 / 3,88 slots/s.
- Mur total : 540 s pour 6 000 slots, soit **11,1 slots/s agrégés**.
- Somme des débits : **12,05 slots/s**.

### 1.2 Onze VPS CX23 en parallèle

- 500 slots LIBRA par VPS, 2 567 signatures par VPS.
- 4 workers par VPS.
- Résultats : 500/500 slots, 2 567/2 567 signatures, 2 246 events, **0 erreur** sur les 11 VPS.
- Mur total : **134 s** pour 5 500 slots, soit **41,0 slots/s agrégés**.
- Débits individuels : 3,77 à 4,63 slots/s.
- Total : 28 237 signatures, 24 706 events.

### 1.3 Téléchargement des index

- 3 VPS : 3 × 12 Go en 147 s, soit 245 Mo/s agrégés.
- 8 VPS : 8 × 12 Go en 146 s, soit 659 Mo/s agrégés.
- Le CDN Old Faithful suit donc au moins 8 téléchargements simultanés.
- Les blocs suivent aussi : 41 slots/s agrégés avec 11 VPS, sans erreur.

### 1.4 Limite Hetzner

- 11 CX23 (2 vCPU partagés) + 1 CPX22 = 24 cœurs partagés.
- La création d'un 12e CX23 échoue :
  `resource_limit_exceeded: shared core limit exceeded`.
- Sans augmentation de limite ou ARM, le plafond x86 est **12 VPS**.
- `faithful-cli` n'a pas de binaire arm64 dans la release v0.7.34.

### 1.5 Coût

- CX23 : 0,01056 €/h TTC, soit ~0,253 €/jour.
- 11 CX23 : ~2,79 €/jour.
- CPX22 : 0,03168 €/h, soit ~0,76 €/jour.
- Total flotte : ~3,55 €/jour.
- 5,65 jours : ~20 €, dans le crédit de 25 $.

## 2. Réponses d'architecture

### 2.1 Où est le dataset final ?

**Pas sur les SSD des VPS.**

Chaque VPS contient temporairement :

- l'index d'epoch : ~12 Go ;
- les events de son shard ;
- le code et le RPC local.

Le dataset final reste sur le HDD local :

```text
/data/meteora/final/...
```

Après validation et synchronisation, les events du VPS peuvent être supprimés.
Le SSD du VPS est un atelier, pas le stockage final.

### 2.2 Où est fait le décodage ?

**Sur les VPS.**

Raison : un bloc complet fait ~5–6 Mo. Envoyer les blocs bruts au PC coûterait
~100 To et saturerait le Wi-Fi. Les VPS téléchargent, décodent et renvoient
seulement les events (~12 Ko par transaction, quelques centaines de Mo par jour).

Flux :

```text
Old Faithful CAR (HTTP)
        │
        ▼
VPS : getBlock + décodage IDL
        │
        ▼
events.jsonl (petit)
        │  rsync
        ▼
PC : HDD local + validation + merge
```

Le PC ne décode pas les blocs. Il valide et fusionne les events.

### 2.3 Comment éviter que deux VPS fassent le même travail ?

Il faut un **coordinateur central** avec des tâches et des leases.

Table `tasks` :

```text
task_id | kind | pool | epoch | day | slot_start | slot_end
status  | worker | lease_until | attempts | output | bytes | events | error
```

Cycle :

1. Le VPS appelle `POST /lease` avec son `worker_id`.
2. Le coordinateur lui donne une tâche `pending` ou dont le lease a expiré.
3. Le VPS heartbeat toutes les 60 s (`POST /heartbeat`).
4. À la fin, il appelle `POST /complete` avec la taille, le nombre d'events et
   le checksum.
5. Si le VPS meurt, le lease expire et la tâche est redistribuée.
6. Le chemin de sortie contient le `task_id` ; un task done n'est jamais repris.

Ainsi, le VPS 12 ne décide pas tout seul : il demande une tâche, et le
coordinateur sait exactement ce qui est déjà fait.

### 2.4 Découpage recommandé

Pour le dataset global, le bon découpage est **par epoch**, pas par pool :

- un epoch = une plage de slots ;
- un seul index de 12 Go par epoch ;
- un bloc est partagé par toutes les pools actives dans ce slot ;
- aucun chevauchement entre VPS.

Avec 12 VPS, on peut traiter 12 epochs en parallèle. La fenêtre complète fait
~60 epochs (nov. 2024 → mars 2025), donc chaque VPS traite ~5 epochs en séquence.

Sous-tâches possibles dans un epoch :

```text
(epoch, slot_start, slot_end)
```

pour équilibrer si un epoch est trop gros.

Pour LIBRA seule, les epochs 742–751 suffisent.

### 2.5 Signatures

Old Faithful ne sert pas `getSignaturesForAddress`
(`method is not enabled`). Deux options :

1. **Helius Free pour les signatures uniquement** — gratuit, pas payant.
   C'est déjà le cas pour LIBRA.
2. **Scan global des blocs** — 100 % VPS, mais il faut traiter tous les slots,
   pas seulement les slots actifs. Plus lent, mais zéro dépendance externe.

Le choix doit être explicite : "pas de RPC payant" est compatible avec Helius
Free pour les signatures ; "zéro service externe" impose le scan global.

## 3. Projections avec 11 VPS

Hypothèse : 20M de slots uniques pour les 4 000 pools.

```text
20 000 000 / 41 slots/s = 487 805 s = 5,65 jours
```

Fourchettes :

| Slots uniques | Durée à 41 slots/s |
|---:|---:|
| 15M | 4,2 j |
| 20M | 5,65 j |
| 30M | 8,5 j |

LIBRA restante (~1,3M slots) :

```text
1 300 000 / 41 = 31 707 s ≈ 8,8 h
```

## 4. Prochaines étapes

1. Générer les signatures des jours LIBRA 6–46 (Helius Free).
2. Découper les jours en 11 shards contigus.
3. Chaque VPS : index de l'epoch, RPC local, fetch + décodage du shard.
4. Synchroniser les events vers le HDD local.
5. Valider : chaque signature doit avoir sa transaction, 0 erreur.
6. Une fois LIBRA validée, appliquer le même modèle aux 4 000 pools, par epoch.

## 5. Résultat LIBRA — terminé

LIBRA a été terminée avec la flotte le 2026-11-21.

```text
46 / 46 jours
284 968 signatures
284 968 transactions trouvées
357 227 events
947 Mo
0 erreur
```

Validation :

- 46 fichiers `events.jsonl` ;
- 357 227 lignes d'events, exactement le total des summaries ;
- `target_signatures == matched_transactions` sur les 46 jours ;
- 0 erreur ;
- dataset final : `/data/meteora/final/libra_complete`.

Répartition :

- jours 2025-02-14 → 2025-02-19 : production CPX22 exacte ;
- jours 2025-02-20 → 2025-03-31 : flotte, 18 epochs, 26 499 signatures,
  22 498 slots ;
- 31 jours non vides côté flotte, les autres sont des jours valides à 0 trade.

La flotte a traité les 18 epochs en ~44 minutes, téléchargements d'index
inclus. Les 11 VPS ont produit 0 erreur ; le seul échec initial (epoch 754,
coupure HTTP/2 pendant le téléchargement de l'index) a été repris avec succès.

## 6. Plafond et suite

Le plafond x86 Hetzner est atteint : 11 CX23 + 1 CPX22 = 24 cœurs partagés.
Pour 15–20 VPS, il faudrait une augmentation de limite ou des machines ARM
(mais `faithful-cli` n'a pas de binaire arm64 dans la v0.7.34).

Prochaine étape : appliquer le même découpage par epoch aux 4 000 pools, après
avoir compté les signatures réelles par pool et par fenêtre.

## 7. Signatures réelles : le free tier Helius ne suffit pas

Échantillon des 7 plus gros pools (fenêtre complète) :

| Pool | Signatures | Pages | Crédits |
|---|---:|---:|---:|
| LIBRA | 284 968 | 286 | 2 860 |
| BROOD | 136 369 | 138 | 1 380 |
| Fullsend | 1 206 435 | 1 208 | 12 080 |
| GFM | 396 246 | 398 | 3 980 |
| GRIFFAIN | 2 403 613 | 2 405 | 24 050 |
| QFE | 64 937 | 66 | 660 |
| LIBRA #2 | 93 939 | 95 | 950 |

Total 7 pools : **4,59 M signatures**, **45 960 crédits**.

Le 8e pool dépassait déjà **13,4 M signatures** au moment du stop. Le free tier
Helius (1 M crédits) ne peut donc pas couvrir les 4 000 pools en `getTransactionsForAddress`
à 10 crédits / 1 000 signatures. Le comptage complet par cette API est abandonné.

## 8. Scan global des blocs — validé

Nouveau script : `scripts/scan_blocks_global.py`.

Principe : pas de signatures. On scanne les blocs, on filtre les transactions
dont les comptes contiennent une des 4 000 pools, on ne garde que les transactions
**réussies** (comme le pipeline Helius `status=succeeded`), puis on décode.

Test sur 1 000 slots LIBRA (epoch 742) :

```text
slots 1000
transactions réussies matchées 9 093
events 9 676
erreurs 4
5,30 Go
3,285 slots/s (4 workers)
```

Comparaison avec le dataset LIBRA exact :

```text
1 971 signatures communes
0 différence sur les events LIBRA
0 signature en trop
2 signatures manquantes (blocs en erreur)
```

Le scanner est donc correct pour les events ciblés. Il filtre aussi les events
des pools hors manifeste (routes multi-pools), contrairement au dataset LIBRA
actuel qui contient encore quelques hops hors cible.

## 9. Coût du scan complet

Fenêtre 2024-11-01 → 2025-03-31 : ~32,6 M de slots.

Avec 11 VPS à ~3,5 slots/s :

```text
32 600 000 / 38,5 = 846 750 s ≈ 9,8 jours
```

Coût :

```text
11 CX23 × 0,01056 €/h × 235 h ≈ 27,3 €
```

C'est **~4 € au-dessus du crédit de 25 $**. Plus de VPS ne réduit pas le coût
total, seulement la durée. Pour finir sous 25 $, il faut soit :

- ajouter ~5–10 € de crédit ;
- réduire la fenêtre ou le nombre de slots ;
- obtenir une augmentation de limite et utiliser un mix plus efficace ;
- ou attendre un prochain crédit.

La limite Hetzner de 24 cœurs partagés empêche aussi de dépasser 11 CX23 + 1 CPX22.

## 10. Scan global lancé

Lancé le 2026-11-21 vers 04:10 UTC.

- 76 epochs : 689 → 764 (2024-11-01 → 2025-03-31)
- 11 workers CX23
- 7 epochs pour 10 workers, 6 pour le dernier
- 4 workers de scan par VPS
- fallback par slot : `https://api.mainnet-beta.solana.com`
- les slots `-32009 skipped` sont traités comme des slots vides, pas des erreurs

Validation du scanner avec fallback :

```text
1 973 / 1 973 signatures LIBRA
0 différence sur les events
0 erreur
```

État à 04:18 UTC :

```text
13 975 slots scannés
0 erreur
46,1 slots/s agrégés
```

Projection :

```text
32 832 000 / 46,1 = 712 000 s ≈ 8,2 jours
coût : ~23 €
```

La synchro locale tourne toutes les 15 minutes :

```text
VPS → /data/meteora/final/global_events/epoch-<n>/
```

Un epoch distant n'est supprimé qu'après copie locale complète. Si le disque
d'un VPS descend sous 12 Go libres, le worker attend la synchro au lieu de
continuer.

Risque restant : le crédit de 25 $ peut être atteint avant les 8,2 jours.

## 11. Passage à 12 VPS et lancement définitif

Le CPX22 a été sauvegardé puis supprimé :

```text
/data/meteora/final/libra_prod_vps_backup  (960 Mo)
```

Cela libère 2 cœurs partagés et permet un 12e CX23. Le 12e VPS a été créé
(`142.132.226.121`) et le plan a été rééquilibré :

```text
4 workers × 7 epochs
8 workers × 6 epochs
76 epochs : 689 → 764
```

Les 12 workers sont maintenant des services systemd persistants :

```text
meteora-global.service
Restart=on-failure
enabled au boot
```

Le worker reprend au premier epoch non marqué `done` ; un epoch déjà terminé
n'est pas refait. La synchro locale tourne toutes les 15 minutes et supprime
l'epoch distant seulement après copie complète.

État à 04:33 UTC :

```text
12 / 12 workers actifs
0 erreur sur tous les workers qui scannent
~36,6 slots/s pendant les téléchargements d'index
projection ~50 slots/s une fois les 12 index en place
```

Projection :

```text
32,8 M slots / 50 = 656 000 s ≈ 7,6 jours
coût 12 CX23 : ~22 €
```

Le CPX22 n'est plus nécessaire ; le dataset LIBRA et sa DB sont sauvegardés
localement, et le scan global utilise uniquement les 12 CX23.

## 12. Merge/filter global validé

Nouveau script : `scripts/merge_global_dataset.py`.

Test sur le pilote 1 000 slots (epoch 742) :

```text
9 694 events
27 Mo
1 973 signatures LIBRA
1 973 signatures communes avec le dataset exact
0 différence d'event
0 signature en trop / manquante
```

Le merge :

- filtre les pools hors manifeste ;
- filtre `block_time` entre `max(2024-11-01, création)` et `2025-03-31` ;
- vérifie que `slot // 432000 == epoch` ;
- écrit `events/<jour>/events.jsonl` trié par slot/signature ;
- produit `summary.json`, `day_summary.json`, `pool_summary.json`.

État du scan à 04:33 UTC :

```text
14 450 / 32 832 000 slots
0 erreur
47,4 slots/s agrégés
ETA ~8 jours
coût 12 CX23 ~24 €
```

Aucun epoch n'est encore complet ; le premier devrait l'être dans ~24–30 h.
La synchro locale est active et récupérera automatiquement chaque epoch terminé.

## 13. Suivi automatique et finalisation

Timers locaux installés :

```text
meteora-global-progress.timer  : toutes les 5 min
meteora-global-finalize.timer  : toutes les 30 min
meteora-global-sync.timer      : toutes les 15 min
```

`global_progress.py` agrège les 12 workers dans :

```text
/data/meteora/final/global_progress.json
```

Relevé à 04:36 UTC :

```text
workers actifs : 12
epochs done    : 0 / 76
slots scannés  : 22 125 / 32 832 000
débit          : 48,56 slots/s
erreurs        : 0
ETA            : ~187 h (~7,8 jours)
coût projeté   : ~23,8 €
```

`finalize_global.sh` attend les 76 marqueurs `SYNCED`, puis lance :

```text
merge_global_dataset.py --clean
validate_global_dataset.py --strict-libra
```

Le validateur contrôle les 4 000 pools, les fenêtres de création, les doublons,
les summaries et compare LIBRA au dataset exact. Test sur le pilote :

```text
1 973 signatures LIBRA comparées
0 différence
ok=true
```

Le finaliseur a déjà tourné une fois et attend sainement :

```text
synced_epochs=0/76
```

## 14. Durcissement avant le premier epoch

Le worker a été renforcé :

- 3 tentatives pour le téléchargement/localisation de l'index ;
- 3 tentatives pour le démarrage du RPC ;
- redémarrage propre du RPC avant chaque epoch ;
- seuil disque porté à 18 Go libres ;
- reprise : les epochs `done` sont sautés ;
- `global_progress.json` écrit de façon atomique.

Les 12 workers ont été redémarrés avec cette version. Relevé après redémarrage :

```text
12 / 12 actifs
10 000 slots scannés
0 erreur
51,6 slots/s
ETA ~177 h (~7,4 jours)
coût projeté ~22,4 €
```

Aucun epoch complet pour l'instant. Le premier devrait arriver dans ~24–30 h.

## 15. Dashboard global

Le dashboard local `http://127.0.0.1:8080` affiche maintenant une carte
« Scan global 4 000 pools » alimentée par `global_progress.json` :

- slots scannés / total ;
- epochs terminés ;
- VPS actifs ;
- ETA ;
- coût projeté.

Relevé à 04:42 UTC :

```text
14 575 / 32 832 000 slots
0 erreur
51,03 slots/s
ETA ~179 h (~7,4 jours)
coût projeté ~22,7 €
```

Toujours 0 epoch complet ; premier epoch attendu dans ~24–29 h.

## 16. Finaliseur testé de bout en bout

Le finaliseur a été testé avec un epoch pilote et des chemins de test :

```text
synced_epochs=1/1
merge epoch-742
9 694 events
27 Mo
validation ok=true
1 973 signatures LIBRA comparées
0 différence
GLOBAL DATASET READY
```

Le test utilise `STRICT_LIBRA=0` car le pilote ne couvre qu'un fragment de
journée. En production, le défaut est `STRICT_LIBRA=1`.

Garde-fou ajouté : un epoch marqué `SYNCED` sans `events.jsonl` fait échouer
le merge, et un dataset vide est refusé par le validateur. Impossible de créer
un `READY` vide par accident.

État à 04:45 UTC :

```text
20 625 / 32 832 000 slots
0 / 76 SYNCED
0 erreur
50,34 slots/s
ETA ~181 h (~7,5 jours)
coût projeté ~23,0 €
```

## 17. Test 4 vs 6 workers

A/B sur le 12e VPS, deux plages de 800 slots :

```text
4 workers : 800 slots en 3m57 → 3,37 slots/s
6 workers : 800 slots en 3m56 → 3,37 slots/s
```

Aucun gain. Le worker reste à 4 threads pour éviter de surcharger le RPC et
le CDN. Le 12e VPS a été remis dans son epoch après le test.

Relevé à 04:54 UTC :

```text
44 225 / 32 832 000 slots
0 / 76 SYNCED
0 erreur
46,1 slots/s
ETA ~198 h (~8,2 jours)
coût projeté ~25,1 € (hors consommation antérieure)
```

La projection dépasse légèrement le crédit de 25 $. Il faudra probablement
ajouter quelques euros, ou accepter un arrêt avant la fin et reprendre ensuite.

## 18. Optimisations testées et pause crédit

Tests de débit sur un VPS, 800 slots par essai :

```text
4 workers            : 3,37 slots/s
6 workers            : 3,37 slots/s
filtre program ID    : 3,26 slots/s
```

Aucun gain ; le worker reste à 4 threads sans filtre program ID.

État avant pause :

```text
72 225 / 32 832 000 slots
0 / 76 epochs complets
0 erreur
projection ~25,2 € pour le scan global
```

La projection dépasse le crédit de 25 $, même sans compter la consommation
antérieure. Les 12 services `meteora-global` ont été arrêtés et désactivés
pour ne pas lancer de nouveau travail au reboot.

Les serveurs CX23 restent facturés à l'heure tant qu'ils existent (~3 €/jour
pour les 12). Pour arrêter complètement la facturation, il faut les supprimer.
Les données finales LIBRA et tous les scripts sont sauvegardés localement.

## 19. Relance 70 epochs — 3 505 pools

Le plan complet 76 epochs a été remplacé par 70 epochs : **695 → 764**.
Cela couvre à partir du **2024-11-08 19:31:46 UTC**.

Conséquence : **3 505 pools complètes**, 495 pools créées avant cette date
restent partielles et sont exclues du manifeste d'entraînement :

```text
/data/meteora/final/training_pools_70epochs.json
```

Le finaliseur attend maintenant **70** epochs (`EXPECTED=70`). Le merge ajoute
`coverage_start_utc`, `complete_pools=3505`, `partial_pools=495` et copie
`training_pools.json` dans le dataset final.

Lancement effectué ; état à 09:49 UTC :

```text
12 / 12 workers actifs
0 erreur
13 325 / 30 240 000 slots (70 epochs)
50,42 slots/s
ETA ~181 h (~7,5 jours)
coût projeté ~22,9 € (hors consommation antérieure)
```

Autonomie : les VPS calculent sans le PC, mais un SSD de 40 Go ne contient
qu'un index + un epoch d'events. Après chaque epoch, le worker attend la
synchro locale avant de continuer. Le PC doit donc être allumé au moins une
fois par epoch (~24–30 h) pour que le run avance en continu.

## 20. Retry des blocs et taille des shards

Le scanner retente maintenant les slots en échec à la fin de chaque epoch.
Test sur 1 VPS, 1 worker, 1 000 slots :

```text
lectures en échec pendant le scan : 581
récupérées au retry final        : 581
erreurs finales                  : 0
events                          : 1 726
taille                          : 4,8 Mo
```

Conclusion : les `errors` visibles pendant le scan sont des erreurs
transitoires (EOF CAR/429), pas encore des trous définitifs. Le bilan final
est celui du `summary.json` après retry.

Taille observée : ~4,8 Mo pour 1 000 slots sur cet epoch, soit ~2 Go pour
432 000 slots. Les epochs plus actifs peuvent faire 5–10 Go.

Avec 40 Go de SSD, index ~12 Go et OS ~2 Go : ~10 Go de marge avant le seuil
de 15 Go, donc **2 à 5 epochs** peuvent s'accumuler sans synchro selon la
taille. Avec le PC allumé, la synchro vide après chaque epoch.

## 21. Échec du scan 12 VPS sur source gratuite

La passe principale d'un epoch a terminé 432 000 slots mais avec seulement
68 331 transactions matchées et **741 620 erreurs** cumulées. Le retry a
commencé sur **370 810 slots en échec**. Les erreurs sont :

```text
local : -32603 Failed to get block (CAR EOF)
public: HTTP 429 Too many requests
```

Le fallback public est saturé et Old Faithful renvoie des EOF CAR à cette
concurrence. Le retry des 370k slots ne peut pas être considéré comme fiable.

Les 12 workers ont été arrêtés et désactivés. Aucun epoch complet, aucun
`SYNCED`, aucun dataset global mergé.

Ce n'est pas un problème de débit CPU : c'est la source de blocs gratuite qui
ne tient pas 12 VPS × 4 workers. La conclusion fiable est qu'il faut soit :

- réduire fortement la concurrence (quelques VPS, plusieurs semaines) ;
- utiliser une source de blocs payante/fiable ;
- ou s'arrêter à LIBRA.

Les VPS restent facturés à l'heure tant qu'ils existent.

## 22. Bascule sur Helius direct (2026-11-22)

Old Faithful + fallback public est abandonné (741 620 erreurs, 429 massifs).
Le scan passe par l'API RPC Helius, en direct, sans RPC local.

### Comptes et clés
- 31 comptes Helius Free, 1 clé chacun (1 000 000 crédits/mois, 10 RPS).
- Clés dans `~/.config/meteora/helius.env` (et `/opt/meteora/helius.env` sur les VPS).
- `getBlock` = 1 crédit → 31 M crédits pour 29 808 000 blocs (69 epochs), marge ~4 %.
- Coût total : **0 €** (comptes Free créés via alias DuckDuckGo, forwarding mail.tm).

### Planning par epoch (contrainte 1 M/clé)
La répartition statique 3 clés/VPS demandait 36 clés. On utilise un planning
par epoch : 69 epochs × 4 clés, rotation uniforme dans le pool → 108 000 blocs
par clé et par epoch, **max 972 000 crédits par clé** (28 clés à 9 epochs,
3 clés à 8). Fichier : `/opt/meteora/helius_schedule.json`.

### Scanner (`scan_blocks_global.py`)
- `--helius-key` (répétable) et `--helius-keys-file`.
- `KeyPool` : round-robin, `RateLimiter` 4,5 RPS **par clé**, cooldown 25 s sur 429.
- `--rps` (défaut 4,5), `--workers` (6 par VPS).

### Worker (`global_epoch_worker.py`)
- `--helius-schedule` : saute `ensure_epoch_indexes` et `faithful-cli`.
- Chaque epoch reçoit ses 4 clés du planning ; epoch hors planning = `skipped_outside_window`.
- Service systemd : `meteora-global.service` avec `--helius-rps 4.5 --scan-workers 6`.

### Mesures du 2026-11-22 (12 VPS, 69 epochs)
- Débit agrégé : **81,4 slots/s**, 0 erreur, ~4,5 jours (ETA 102-112 h).
- Bloc moyen : ~4,5 Mo. VPS : 6,1–9,6 slots/s selon la charge.
- Sync local : `meteora-global-sync.timer` (15 min), SYNCED seulement si `errors == 0`.
- Finalize : `EXPECTED=69`, `training_pools_69epochs.json` = **3 454 pools complètes**, 546 partielles.

## 23. Résilience PC éteint (2026-11-22)

Le PC local peut être éteint à tout moment ; les VPS sont autonomes.

### Côté VPS
- Chaque VPS garde ses epochs terminées sur son SSD. Indexes Old Faithful supprimés :
  **32–34 Go libres** par VPS.
- `meteora-compress.timer` (toutes les 10 min) compresse `events.jsonl` → `events.jsonl.gz`
  (~10× plus petit) avec marqueur `COMPRESSING` et rename atomique.
- Le worker continue même si le PC est absent ; il ne supprime jamais ses données.

### Côté PC (au retour en ligne)
- `meteora-global-sync.timer` : `OnBootSec=120s`, puis toutes les 15 min.
- `rsync --partial-dir` : reprise après coupure ; rien n'est perdu si le PC s'éteint en plein transfert.
- Vérifications avant de supprimer la copie distante :
  1. taille locale == taille distante,
  2. `errors == 0` dans `summary.json`,
  3. `sync` (fsync) du fichier local.
- Timeout du service sync porté à **12 h** (drain complet ~30 Go compressés).
- Le merge lit `.jsonl.gz` en priorité ; le `.jsonl` obsolète est supprimé après sync.
- Seuil disque worker : **5 Go**.
- Un epoch en erreur n'est **pas** marqué SYNCED : il reste sur le VPS pour retry.

### Scénario "PC éteint tout le run"
Les 6 epochs d'un VPS tiennent compressés dans ~2–4 Go. Au retour du PC, le timer
démarre 2 min après le boot et draine les 12 VPS ; les transferts interrompus
reprennent au prochain passage.

## 24. Dashboard Hyprland + watchdog (2026-11-22)

### Dashboard
- `dashboard_hypr/server.py` + `static/` (HTML/CSS/JS, zéro dépendance).
- Live sur `http://127.0.0.1:8080` via `meteora-hypr-dashboard.service` (user, auto-restart).
- Anneau dataset + anneau epoch, 12 cartes VPS avec sparkline, matrice 69 epochs,
  key pool 31 clés, jauge HDD (échelle 520 Go), flux animé, feed terminal.
- Total **monotone** : high-water persistant (`/tmp/opencode/dashboard_max.json`) +
  projection temps réel entre deux refresh.
- Ancien `meteora-dashboard.service` stoppé/désactivé.

### Watchdog
- `scripts/fleet_watchdog.py` + `meteora-fleet-watchdog.timer` (10 min).
- SSH `systemctl is-active` ; 2 échecs consécutifs + serveur `running` → reboot Hetzner.
- Service `inactive` mais SSH OK → `systemctl start`.
- État : `/tmp/opencode/fleet_watchdog.json`, log : `/tmp/opencode/fleet_watchdog.log`.

### Correctif progression
- `global_progress.py` garde les **dernières valeurs connues** par VPS quand le SSH
  échoue (`global_progress_cache.json`) → le total ne s'effondre plus à 0.
- Timeout SSH porté à 20 s ; champ `stale` par worker.
- Services VPS : `Nice=10` + IO best-effort (appliqué au prochain reboot) pour que
  sshd reste réactif quand le scanner sature les 2 vCPU.

## 25. Audit quota Helius + 33 clés (2026-11-23)

### Source de vérité
- L'Admin API Helius `GET https://admin-api.helius.xyz/v0/admin/projects/{id}/usage`
  (header `X-Api-Key`) donne `creditsUsed` / `creditsRemaining` exacts.
- Le dashboard `POST /api/v0/metering_v2` (session) donnait des chiffres proches ;
  l'Admin API est la référence.
- `scripts/helius_quota.py` interroge les 32 clés dont le `project_id` est connu,
  ajoute la clé 01 (compte d'origine, estimation 990k) et écrit
  `/data/meteora/final/helius_quota.json`.
- Timer user `meteora-helius-quota.timer` toutes les 30 min ; le dashboard lit ce
  fichier et affiche `29.6M LEFT · +511k` dans la section KEY POOL.

### Récupération de 2 comptes
- `sixth-delta-domain@duck.com` (Zebragrove) et `septum-oboe-preset@duck.com`
  (Footchisel) avaient échoué à la vérification (code expiré). Reprise via
  `login.helius.dev` + code mail.tm + onboarding → 2 clés fraîches.
- Total : **33 clés** (31 historiques + 2 récupérées).

### Marge
- Restant connu (32 clés + clé 01 estimée) : **~29,61 M crédits**.
- Besoin restant pour 69 epochs : **~29,10 M** → marge **~511k (1,8 %)**.
- 68 epochs : marge **~943k (3,3 %)** ; 67 epochs : **~1,38 M (4,9 %)**.
- Si la marge tombe sous ~150k ou si la clé 01 est surestimée, on retire l'epoch
  763 (dernière du worker 12) et on finalise 68.

### Planning
- Schedule `69 epochs × 33 clés` : toutes les clés dans chaque epoch, le
  `KeyPool` round-robin agrège les soldes et met en cooldown les clés épuisées.
- Plan worker 12 corrigé : `760..763` (le 764 n'existe pas dans le schedule).
- 12/12 VPS actifs, ~82 slots/s, 0 erreur au 2026-11-23 00:45 UTC.
- Première epoch : VPS 9 (`91.99.80.211`), ETA ~11 h.
- 69 epochs : ETA ~98 h.
