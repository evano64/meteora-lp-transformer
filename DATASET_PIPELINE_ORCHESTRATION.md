# Orchestration dataset Meteora via blockchain

Objectif : construire un dataset exact de **4 000 pools Meteora x 5 mois**
(novembre 2024 -> mars 2025), en **full 5 min**, avec le maximum de detail,
dans un budget de **3,6 TiB utiles** sur un **HDD Toshiba 4 To**.

Contraintes materielles :

- pas d'Ethernet : tout passe en **Wi-Fi 6E** ;
- le disque Toshiba 4 To est un **HDD** (3,6 TiB utiles), pas un SSD ;
- le buffer de travail est sur le **SSD systeme : 30–50 Go** ;
- le HDD ne recoit que le dataset final et les index froids.

Hypothese de travail : 1–5 Md de transactions Meteora, 2–6 semaines de
traitement une fois le pipeline stabilise.

## 1. Acces direct a l'archive, avec index

On ne passe **pas** par datastore.sh. On utilise l'archive Solana
Old Faithful, qui expose les donnees et les index necessaires.

### 1.1 Ce que contient l'archive

Old Faithful stocke un **CAR par epoch** (environ 2 jours). Un CAR contient :

- les blocs ;
- les transactions ;
- les signatures.

Les index permettent de passer d'une cle a un CID, puis d'un CID a un
offset dans le CAR :

| Index | Role |
|---|---|
| `sig_to_cid` | signature -> CID de la transaction |
| `cid_to_offset_and_size` | CID -> offset/taille dans le CAR |
| `slot_to_cid` | slot -> CID du bloc |
| `slot_to_blocktime` | slot -> timestamp |
| `sig_exists` | accelere les lookups multi-epoch |
| `gsfa` | adresse -> liste de signatures |

`files.old-faithful.net` heberge les CAR et les index en HTTP avec support
des **Range requests**. On peut donc lire seulement les octets necessaires,
sans telecharger le CAR complet.

### 1.2 Le point important : `gsfa`

L'index `gsfa` (get signatures for address) est **local uniquement** :
il ne peut pas etre utilise a distance. Le construire demande de lire le CAR
complet de chaque epoch, ce qui est incompatible avec un buffer de 30–50 Go.

Donc on ne construit pas `gsfa`. On separe les deux besoins :

1. **Liste des signatures par pool** : obtenue via un RPC archive
   (`getSignaturesForAddress`), SQD, ou une requete BigQuery limitee au
   manifeste. C'est la seule partie qui ne vient pas directement du CAR.
2. **Corps des transactions** : recupere a la demande depuis Old Faithful
   avec `sig_to_cid` + `cid_to_offset_and_size`, sans CAR complet.

### 1.3 Architecture recommandee

```text
RPC archive / SQD / BigQuery
        │  getSignaturesForAddress(pool)
        ▼
SQLite: signatures -> pending
        │
        ▼
faithful-cli rpc (local)
  - epoch configs -> CAR HTTP (files.old-faithful.net)
  - index sig_to_cid + cid_to_offset_and_size (HTTP)
  - cache blocs 8–16 Go
        │  getTransaction(signature)
        ▼
bloc/transaction recupere par Range request
        │
        ▼
buffer SSD 30–50 Go (raw Parquet)
        │
        ▼
decode Meteora -> events
        │
        ▼
state bins/positions
        │
        ▼
agregation 5 min
        │
        ▼
Parquet final sur /data/meteora (HDD Toshiba)
        │
        ▼
validation + checksum -> suppression du raw
```

Variante si le RPC archive n'est pas disponible :

- construire `gsfa` localement a partir des CAR d'epoch, puis supprimer
  les CAR ; c'est beaucoup plus lourd et ce n'est pas la voie par defaut ;
- ou utiliser un fournisseur qui vend les signatures (SQD/Helius).

Le pipeline complet doit etre valide sur **1 pool / 1 jour** avant de
lancer les 4 000 pools.

## 2. Disposition du stockage

### 2.1 HDD Toshiba 4 To (dataset final, `/data/meteora`)

Capacite reelle : **3,6 TiB utiles**, ext4, label `meteora`, monte sur
`/data/meteora`.

| Usage | Taille |
|---|---:|
| Dataset final Parquet | 2,8 TiB max (estimation 0,7–1,1 To) |
| Index chauds/rolling (`sig_to_cid`, `cid_to_offset`) | 0,4 TiB |
| State bins/positions + manifeste | 0,1 TiB |
| Logs, checksums, rapports | 0,1 TiB |
| Marge libre | 0,2–0,3 TiB |

Les index peuvent etre supprimes et re-telecharges : ils ne sont pas
critiques. Le dataset final, lui, est la seule donnee a proteger.

### 2.2 SSD systeme (buffer)

| Usage | Taille |
|---|---:|
| Buffer raw/decode (rolling) | 30–50 Go |
| Cache `faithful-cli` | 8–16 Go |
| SQLite de taches | < 1 Go |
| OS + marge | >= 200 Go libres |

Le buffer est **borne** : ce n'est pas un stockage, c'est une file
d'attente. On le vide en permanence vers le HDD.

### 2.3 Benchmark du HDD

| Test | Resultat |
|---|---:|
| Lecture sequentielle | ~123 Mo/s |
| Ecriture sequentielle (512 Mo, cache) | ~35–41 Mo/s |
| Ecriture directe longue | peut descendre vers 9 Mo/s |
| Interface | USB 3.0 5 Gbps |
| Type | HDD 2,5" Toshiba, comportement SMR |

Consequences : ecrire des **gros fichiers Parquet sequentiels** (128–512 Mo),
eviter les petites ecritures aleatoires, compacter par lots. Le buffer SSD
absorbe les rafales ; le HDD n'est pas fait pour du random I/O.

## 3. Buffer 30–50 Go : fonctionnement exact

### 3.1 Cycle d'un lot

1. Un **fetch worker** recupere un lot de signatures (256 Mo–2 Go de
   transactions brutes) et l'ecrit en Parquet compresse sur le SSD.
2. Un **decode worker** lit ce lot, decode les instructions Meteora, produit
   les evenements normalises.
3. Le **state worker** met a jour les bins et positions du pool.
4. L'**aggregator** ecrit les lignes 5 min dans un fichier Parquet temporaire.
5. Le writer fait un `rename` atomique vers le HDD.
6. Le checksum et le nombre de lignes sont verifies.
7. Le lot raw est supprime du SSD.

Un lot n'est supprime qu'apres validation. En cas de coupure, on rejoue le
lot : les ecritures sont idempotentes (cle pool + timestamp + signature).

### 3.2 Watermarks

- **High watermark : 45 Go** -> on arrete les fetch workers.
- **Low watermark : 25 Go** -> on les relance.
- Si le buffer descend sous 10 Go, on peut reduire la concurrence fetch.
- Si le buffer reste au high watermark, c'est que le decode/aggregation est
  le goulot : on reduit le fetch, on ne pousse pas plus loin.

### 3.3 Tailles de lot

| Parametre | Valeur |
|---|---:|
| Lot raw | 256 Mo–2 Go |
| Lignes par lot | 100 k–1 M selon la taille des tx |
| Fichier Parquet final | 128–512 Mo |
| Compaction | quand > 20 petits fichiers par partition |

Avec 30–50 Go, on a donc **20–100 lots** en vol. C'est largement suffisant
pour absorber les variations du Wi-Fi et du CPU.

### 3.4 Pourquoi ca tient

Le buffer ne contient jamais :

- le CAR complet d'une epoch (centaines de Go) ;
- l'historique complet d'un pool ;
- les swaps bruts de plusieurs mois.

Il contient seulement :

- les transactions du lot courant ;
- les evenements decodes du lot ;
- l'etat courant des pools selectionnes (quelques Go au total).

## 4. Logiciels

- `faithful-cli` (Old Faithful) : serveur RPC local, fetch par CID,
  lecture des index.
- `carbon` + `carbon-meteora-dlmm-decoder` : decodage des instructions
  Meteora.
- Notre pipeline Python `meteora_lp/indexer/*` : reconstruction bins,
  positions et agregats 5 min.
- Python `mg2`, `pyarrow`, DuckDB : Parquet et verification.
- SQLite : file de taches, signatures, checkpoints.
- `fio`, `curl`, `iw` : benchmarks disque et Wi-Fi.

## 5. Arborescence

```text
/data/meteora/                    # HDD Toshiba 3,6 TiB
  indexes/                        # index HTTP mis en cache
  state/{pool}.json               # etat bins/positions
  final/
    pool_state_5m/date=.../*.parquet
    bin_state_5m/date=.../*.parquet
    liquidity_events/date=.../*.parquet
    positions/pool=.../*.parquet
  manifest/
  logs/
  checksums/

/var/tmp/meteora/                 # SSD systeme, buffer 30–50 Go
  raw/                            # transactions brutes du lot
  decoded/                        # evenements du lot
  staging/                        # Parquet avant rename vers HDD
  tasks.sqlite
```

## 6. Phases et gates

### Phase 0 — Preparation (1–2 jours)

- HDD Toshiba deja formate en ext4 et monte sur `/data/meteora` ;
- mesurer le Wi-Fi : debit, latence, perte, stabilite ;
- installer `faithful-cli`, Carbon, dependances Python ;
- benchmark SSD et HDD (fait : lecture ~123 Mo/s, ecriture ~35–41 Mo/s) ;
- creer la base SQLite de taches ;
- verifier l'acces HTTP a `files.old-faithful.net` (Range request).

Gate 0 :

- HDD monte et accessible en ecriture (`/data/meteora`, 3,6 TiB) ;
- debit Wi-Fi stable mesure ;
- `faithful-cli --help` OK ;
- un `getTransaction` de test passe par le RPC local.

### Phase 1 — Pilote LIBRA (1–2 jours)

- 1 pool cree en fevrier 2025 ;
- 1 jour de transactions ;
- signatures -> fetch -> decode -> bins -> 5 min ;
- comparaison API 5 min et etat RPC.

Gate 1 :

- 0 incoherence OHLC ;
- volumes/frais reconciles ;
- bins coherents ;
- reprise apres coupure OK.

### Phase 2 — 10 pools (3–5 jours)

- 10 pools varies (bin steps, TVL, age, tokens) ;
- mesurer : tx/s, Go/jour, taux d'echec, latence Wi-Fi ;
- verifier la reprise et l'idempotence ;
- extrapoler le temps pour 4 000 pools.

Gate 2 :

- debit stable ;
- stockage sous budget ;
- pas de fuite memoire ;
- buffer jamais au-dela de 45 Go.

### Phase 3 — 4 000 pools (2–4 semaines)

- file de signatures par pool ;
- fetch concurrent adapte au Wi-Fi (4–8 workers) ;
- decode (4–6 workers CPU) ;
- state + aggregation en continu ;
- suppression des raw apres validation ;
- checkpoints toutes les 100 pools.

Gate 3 :

- > 95 % des pools complets ;
- validation OK ;
- taille finale conforme a l'estimateur.

### Phase 4 — Finalisation (3–7 jours)

- compaction Parquet ;
- checksums ;
- manifeste final ;
- rapport de couverture ;
- tests de non-regression ;
- archivage des logs.

## 7. Dimensionnement CPU/RAM

Avec 8 cœurs / 16 threads et 39 Go de RAM :

- 4–8 fetch workers reseau (adaptatif) ;
- 4–6 decode workers CPU ;
- 1 writer Parquet ;
- 1 orchestrateur ;
- ne pas depasser ~12 processus actifs.

Le GPU n'est pas utilise pour le decodage. Il reste disponible pour
l'entrainement.

## 8. File de taches

Table `pools` :

- pool, token, split, created_at, status, signed_count, fetched_count,
  decoded_count, error.

Table `signatures` :

- signature, pool, slot, block_time, status(fetch/decode/done/error),
  attempts.

Table `batches` :

- batch_id, pool, date_start, date_end, stage, bytes, checksum.

Chaque etape est **idempotente** : on peut relancer sans doublon.

## 9. Gestion de l'etat initial

Deux cas :

1. pool cree dans la fenetre -> etat initial vide ;
2. pool plus ancien -> replay depuis la creation ou snapshot Corvus.

Regle : **ne pas inclure un pool ancien sans etat initial valide**.

Pour tenir 2–6 semaines, prioriser les pools crees dans la fenetre, puis
ajouter les pools anciens au fur et a mesure.

## 10. Validation

- OHLC : high >= max(open,close), low <= min(open,close) ;
- volumes/frais par bin = pool ;
- supply/reserves >= 0 ;
- active bin coherent ;
- comparaison API 5 min ;
- snapshots RPC aleatoires ;
- checksums Parquet ;
- taux de mismatch documente.

## 11. Capacite estimee

Estimateur : `scripts/estimate_dataset_capacity.py`.

Hypothese : 4 000 pools, 5 mois, 467 M swaps/mois, tous les swaps bruts
conserves, bins avec liquidite.

| Composant | Bas | Central | Haut |
|---|---:|---:|---:|
| `bin_state_5m` | 181 Go | 317 Go | 544 Go |
| `pool_state_5m` | 10 Go | 16 Go | 24 Go |
| `liquidity_events` | 10 Go | 16 Go | 23 Go |
| `positions` | 2 Go | 3 Go | 5 Go |
| `swaps_raw` | 164 Go | 257 Go | 421 Go |
| **Total + 10 %** | **404 Go** | **669 Go** | **1,12 To** |

Avec 3,6 TiB utiles, il reste donc **~2,5 TiB de marge**. On peut :

- conserver tous les swaps bruts ;
- stocker tous les bins avec liquidite ;
- garder une copie de validation ;
- etendre plus tard a 10 mois (~1,3 To central) si le pilote confirme les
  debits.

## 12. Planning realiste

| Semaine | Tache |
|---|---|
| S0 | HDD, Wi-Fi, install, base de taches |
| S1 | pilote LIBRA, 10 pools, mesure de debit |
| S2–S4 | 4 000 pools, fetch/decode/aggregate |
| S5 | state final, validation, compaction |
| S6 | rapport, checksums, archive |

Si le debit est plus faible, prevision ajustee apres la phase 2.

## 13. Risques

- Wi-Fi instable -> petits lots, reprise, checksums, watermarks ;
- index indisponible -> fallback SQD/Helius pour les signatures ;
- etat initial manquant -> exclure les pools anciens ou replay ;
- HDD lent en I/O aleatoire -> ecriture sequentielle, compaction ;
- buffer plein -> backpressure, reduction du fetch ;
- OOM -> reduire les workers ;
- donnees manquantes -> marquer le pool incomplet, ne pas l'inclure ;
- `gsfa` impossible a distance -> ne pas l'utiliser, passer par un RPC
  archive pour les signatures.

## 14. Premiere action

1. HDD deja pret : `/data/meteora`, ext4, 3,6 TiB. Verifier avec
   `df -hT /data/meteora`.
2. Mesurer le debit Wi-Fi reel (`curl` sur un fichier de 1 Go de
   `files.old-faithful.net`, plus `ping` et `iw dev link`).
3. Installer `faithful-cli` et Carbon.
4. Configurer un epoch de test en HTTP avec `sig_to_cid` et
   `cid_to_offset_and_size`.
5. Lancer le pilote LIBRA 1 pool / 1 jour.

Ne pas lancer les 4 000 pools avant le Gate 2.
