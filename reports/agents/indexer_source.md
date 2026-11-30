# Rapport agent `indexer_source`

Date : 2026-11-19
Workspace : `/tmp/opencode/lp_agents/indexer_source`
Python : `/home/legrandmonarqque/mg2/bin/python`

## 1. Resume

L'agent `indexer_source` livre un adaptateur qui filtre des transactions SolArchive
(ou des Parquet locaux) sur :

- la presence du programme DLMM `LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo`
  dans `accounts` ;
- la presence d'au moins une des pools du manifest dans `accounts` ;
- une plage de dates UTC ;
- une deduplication `(signature, pool)` et une table une ligne par signature.

Il produit des partitions journalieres Parquet ou JSONL, un cache local des shards,
un manifest de run, et un mode `--limit` / `--max-files-per-day` pour les tests.

**Point critique confirme** : SolArchive ne contient ni instructions decodees, ni
instructions internes, ni bin IDs. Il ne peut pas remplacer `getTransaction` RPC +
decodage IDL. De plus, l'archive verifiee s'arrete au **2025-12-05**, alors que la
majorite des fenetres du manifest `runs/selected_dataset` sont en 2026.

## 2. Fichiers

| Fichier | Statut | Role |
|---|---|---|
| `meteora_lp/indexer/source.py` | cree | Coeur : manifest, partitions, cache, filtre DuckDB, ecriture, manifest de run. |
| `meteora_lp/indexer/__init__.py` | cree | Marqueur de package (necessaire pour `meteora_lp.indexer.source`). |
| `scripts/indexer/source_signatures.py` | cree | CLI `--start/--end`, `--input`, `--pools`, `--limit`, `--dry-run`, etc. |
| `tests/test_indexer_source.py` | cree | 16 tests unitaires avec Parquet synthetique, sans reseau. |
| `AGENT_REPORT.md` | cree | Ce rapport. |

Aucun fichier existant du coeur (`env.py`, `ppo.py`, `model.py`, etc.) n'a ete modifie.
`runs/`, `models/`, `vendor/` n'ont pas ete modifies ; les sorties de test sont dans
`runs_agent/`.

Dependances runtime : `pyarrow` et `duckdb>=2.0`. Elles sont presentes dans le
venv `mg2` mais ne sont pas declarees dans `pyproject.toml` (fichier hors
perimetre). A ajouter en extra `indexer` lors de l'integration ; le module leve
une `SourceError` explicite si elles manquent.

## 3. Interface de sortie exacte

### 3.1 Arborescence

```text
<output>/
  manifest.json
  pool_signatures/
    part-YYYY-MM-DD.parquet        # ou .jsonl
  signatures/
    part-YYYY-MM-DD.parquet        # ou .jsonl ; absent si --no-unique-index
```

`--format parquet|jsonl|both` (defaut `parquet`). Les deux tables ont **le meme
schema**. La table `pool_signatures` est la reference pour le decodage ; la table
`signatures` sert a ne fetcher chaque transaction qu'une seule fois via RPC.

### 3.2 Schema Arrow

| Colonne | Type Arrow | Nullable | Semantique |
|---|---|---:|---|
| `signature` | `string` | non | Signature base58 de la transaction. |
| `pool` | `string` | non | Pool DLMM de la ligne. Dans `signatures`, pool primaire = `pools[0]`. |
| `pool_name` | `string` | non | Nom du manifest, `""` si inconnu. |
| `pools` | `list<string>` | non | Toutes les pools selectionnees presentes dans la transaction, ordre du manifest. |
| `n_pools` | `int32` | non | `len(pools)`, toujours >= 1. |
| `block_slot` | `int64` | non | Slot du bloc. |
| `block_timestamp` | `int64` | non | Secondes Unix **UTC** (pas un timestamp Arrow). |
| `tx_index` | `int64` | oui | Index de la transaction dans le bloc (`index` SolArchive). |
| `status` | `string` | non | Normalise : `success`, `failed`, `unknown`. |
| `raw_status` | `string` | non | Statut source brut (`Success`, `Fail`, `Failed`, ...). |
| `success` | `bool` | oui | `true`/`false`, `null` si statut inconnu. |
| `error` | `string` | oui | Erreur brute si echec. |
| `source` | `string` | non | `solarchive` ou `local`. |
| `source_file` | `string` | non | Nom du shard Parquet source, `""` si inconnu. |
| `day` | `string` | non | Jour UTC `YYYY-MM-DD` derive de `block_timestamp`. |

Invariants :

- `pool_signatures` : cle unique `(signature, pool)`.
- `signatures` : cle unique `signature` ; `pool == pools[0]`.
- Une transaction qui touche plusieurs pools produit plusieurs lignes dans
  `pool_signatures`, avec le meme `pools` sur chaque ligne. Dans `signatures`, une
  seule ligne est conservee, avec `pool` = pool primaire.
- `pools` est ordonne selon l'ordre du manifest, pas selon l'ordre des comptes.
- Un statut SolArchive reel `Fail` est normalise en `status="failed"` et
  `success=false` ; `raw_status` conserve `Fail`.

### 3.3 `manifest.json`

Cles principales :

```json
{
  "schema_version": "1",
  "created_at": "...",
  "updated_at": "...",
  "program": "LBUZ...",
  "source": "solarchive",
  "source_dataset": "solarchive/solarchive",
  "date_start": "2025-12-01",
  "date_end": "2025-12-01",
  "pool_count": 115,
  "pool_split_count": {"test": 34, "train": 66, "val": 15},
  "config": {"limit": 100, "max_files_per_day": 1, "output_format": "parquet"},
  "outputs": {
    "pool_signatures": {"path": "pool_signatures", "unique_key": ["signature", "pool"]},
    "signatures": {"path": "signatures", "unique_key": ["signature"]}
  },
  "schema": [{"name": "signature", "type": "string", "description": "..."}],
  "partitions": [{"day": "2025-12-01", "files_scanned": 1, "bytes_scanned": 502949256, "cache_hits": 0}],
  "missing_partitions": [],
  "coverage_warning": null,
  "days": [{"day": "2025-12-01", "rows": 100, "unique_signatures": 93, "pools": 22, "written": 1}],
  "totals": {
    "rows": 100,
    "unique_signatures": 93,
    "days": 1,
    "pools_seen": 22,
    "files_scanned": 1,
    "bytes_scanned": 502949256,
    "cache_hits": 0,
    "missing_partitions": 0,
    "truncated_by_limit": true
  },
  "limitations": ["..."]
}
```

`totals.rows` et `totals.unique_signatures` incluent les jours deja presents lors
d'un resume. `totals.truncated_by_limit=true` signifie que `--limit` a ete atteint :
la sortie n'est pas complete.

### 3.4 Lecture cote agents

RPC, liste unique :

```python
import pyarrow.dataset as ds

table = ds.dataset("<output>/signatures", format="parquet").to_table(
    columns=["signature", "block_slot", "block_timestamp", "success"]
)
```

Decodage, mapping signature -> pools :

```python
import duckdb

rows = duckdb.sql("""
    SELECT signature, pool, pools, block_slot, block_timestamp,
           tx_index, status, success
    FROM read_parquet('<output>/pool_signatures/*.parquet')
    WHERE success IS NOT false
""").fetchall()
```

### 3.5 API Python

```python
from datetime import date

from meteora_lp.indexer.source import (
    PoolRef,
    load_pools,
    scan_parquet_files,
    collect_signatures,
    read_output_rows,
    output_schema,
)

pools: list[PoolRef] = load_pools("runs/selected_dataset/manifest.json")

# Filtre bas niveau sur un ou plusieurs Parquet (generateur, pas d'ecriture).
rows = scan_parquet_files(
    ["sample.parquet"],
    pools,
    start_ts=1764547200,
    end_ts=1764633600,
    limit=100,
    source="local",
)

# Pipeline complet : partitions, cache, ecriture, manifest.
manifest = collect_signatures(
    pools,
    start=date(2025, 12, 1),
    end=date(2025, 12, 1),
    output_dir="runs_agent/solarchive_signatures",
    source="solarchive",
    cache_dir="runs_agent/cache",
    max_files_per_day=1,
    limit=100,
)

rows = read_output_rows("runs_agent/solarchive_signatures/pool_signatures")
schema = output_schema()  # pyarrow.Schema
```

## 4. Fonctionnement

1. `load_pools()` lit `runs/selected_dataset/manifest.json`, ignore les 4 entrees
   dont la collecte a echoue (`error` sans `file`), deduplique et filtre par split.
   115 pools exploitables sur 119 entrees.
2. Pour SolArchive, `fetch_day_partition()` interroge
   `txs/YYYY-MM-DD/index.json` (l'index global du dataset est incomplet et s'arrete
   en 2022). Les URLs de fichiers de l'index pointent vers `data.solarchive.org` et
   renvoient 404 ; l'adaptateur construit donc les URLs Hugging Face `resolve`.
3. `download_partition_file()` telecharge dans
   `<cache>/txs/YYYY-MM-DD/<shard>.parquet`, avec fichier temporaire `.part`,
   controle de taille, verification SHA256 optionnelle (`--verify-sha256`) et
   reutilisation du cache si la taille correspond.
4. `scan_parquet_files()` lance DuckDB sur les colonnes minimales
   (`signature`, `block_slot`, `block_timestamp`, `index`, `status`, `err`,
   `accounts`, `filename`) et applique les predicats :
   `list_contains(keys, programme)` et `list_has_any(keys, pools)`.
5. Les lignes sont dedupliquees, triees, ecrites par jour, puis le manifest est
   mis a jour. `--limit` ajoute un `ORDER BY` pour rendre l'echantillon
   reproductible.

## 5. Tests

Commande :

```bash
cd /tmp/opencode/lp_agents/indexer_source
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_indexer_source.py -q
```

Resultat :

```text
16 passed
```

Suite complete du workspace, pour verifier l'absence de regression :

```text
71 passed, 415 subtests passed
```

Couverture des tests :

- filtre programme + pool, exclusion si programme absent, si seule une pool non
  selectionnee est presente, si `block_timestamp` est nul ;
- deduplication d'une signature dupliquee et d'un compte duplique ;
- transaction multi-pools : 2 lignes `(signature, pool)` et `pools` complet ;
- normalisation `Success`/`Fail`/`Failed`/`None` ;
- support de `block_timestamp` en timestamp Arrow et en string ISO (schema JSON) ;
- support d'un Parquet minimal sans `index`/`status`/`err` (schema adaptatif) ;
- bornes de dates UTC, fin exclusive ;
- `--limit` sur les lignes et pas de partition vide future quand tronque ;
- collecte locale Parquet : fichiers journaliers, table unique, manifest, schema ;
- reprise sans reecriture des jours deja presents ;
- sortie JSONL et `--no-unique-index` ;
- cache d'index journalier (deuxieme appel sans reseau) ;
- filtre de dates sur les chemins locaux ;
- CLI de bout en bout via `main([...])`.

Aucun test ne fait d'appel reseau.

## 6. Mesures sur un vrai jour SolArchive

Verifications effectuees le 2026-11-19 :

| Verification | Resultat |
|---|---|
| Derniere partition disponible | `2025-12-05` (HTTP 200) |
| `2025-12-06` | HTTP 404 |
| Index global `txs/index.json` | 128 partitions, s'arrete au `2022-04-30` : inutilisable pour la couverture |
| Partition `2025-12-01` | 304 shards, 154 969 007 792 octets (154,97 Go) |
| Premier shard `000000000000.parquet` | 502 949 256 octets (502,9 Mo) |

Test de collecte reelle, un seul shard, 100 lignes maximum :

```bash
/home/legrandmonarqque/mg2/bin/python scripts/indexer/source_signatures.py \
  --start 2025-12-01 --end 2025-12-01 \
  --max-files-per-day 1 --limit 100 \
  --output runs_agent/real_probe \
  --cache-dir runs_agent/cache \
  --format parquet --overwrite
```

Resultats :

- telechargement : **502,9 Mo en 15,2 s**, soit ~33,2 Mo/s ;
- scan DuckDB du shard : ~0,5 s pour atteindre 100 lignes ;
- 100 lignes `(signature, pool)`, **93 signatures uniques** ;
- **22 pools** du manifest touchees ;
- statuts : 27 `success`, 73 `failed` (les echecs sont inclus par defaut) ;
- 11 lignes avec `n_pools=2`, 3 lignes avec `n_pools=3` ;
- cache chaud : 0,6 s pour relancer avec `--limit 10`, sans reseau.

Echantillon local reel (100 transactions du pool SOL-USDC `HTvjz...`, extraites
par une requete DuckDB distante sur le meme shard) :

- creation : 18,9 s, fichier **177 Ko** ;
- scan local : 0,2 s, 100 lignes, 100 signatures uniques.

Ces mesures ne sont pas un benchmark de production : un jour complet represente
100-155 Go et 250-300 shards. Le shard de 503 Mo est ~0,35 % d'une journee.

### Couverture du manifest `selected_dataset`

Sur les 115 fenetres collectees :

| Couverture SolArchive (<= 2025-12-05) | Nombre |
|---|---:|
| Fenetre entierement couverte | 2 (`Fartcoin`, `GIGA`) |
| Fenetre partiellement couverte | 1 (`xSOL`, commence le 2025-12-04) |
| Fenetre non couverte (2026) | 112 |

Conclusion : SolArchive ne peut pas produire l'historique des 112 autres fenetres.
Il faut soit une collecte RPC forward, soit un fournisseur de donnees decodees
(datastore.sh ou equivalent), soit reduire l'analyse aux 3 fenetres couvertes.

## 7. Limites (a lire avant integration)

1. **Pas d'instructions** : `accounts` donne les comptes de la transaction, pas
   les comptes de chaque instruction. On ne sait pas si la pool apparait dans
   l'instruction DLMM, dans une instruction voisine, ou comme compte read-only.
   Le filtre est un filtre de **candidats**.
2. **Pas de bin IDs** : aucune information de bin array, position, liquidite par
   bin, `active_id`, `start_bin_id`/`end_bin_id`, frais par bin, etc. Il faut
   `getTransaction` RPC + IDL DLMM pour les obtenir.
3. **Pas d'instructions internes** : les CPI ne sont pas exposes avec leur chemin.
   Le decodage RPC doit parcourir `meta.innerInstructions` et les comptes charges
   des transactions versionnees.
4. **SolArchive s'arrete au 2025-12-05** (verifie). Les fenetres 2026 ne sont pas
   couvertes. BigQuery public s'est arrete en mars 2025 ; SolArchive va plus loin
   mais ne resout pas 2026.
5. **Faux positifs possibles** : une transaction peut referencer le programme et
   une pool sans executer de swap/add/remove. Le decodage doit confirmer.
6. **Transactions echouees incluses** : `status="failed"` est conserve. Pour la
   reconstruction d'etat, filtrer `success IS TRUE`; pour l'analyse d'echecs, les
   garder.
7. **Volume** : le filtre lit la colonne `accounts`, soit ~64 Mo compresses par
   row group de 131k transactions, et 100-155 Go par jour. Un scan de 30 jours est
   de l'ordre du To. Utiliser des fenetres ciblees, le cache et `--max-files-per-day`.
8. **Pas de reprise partielle d'un shard** : le telechargement est atomique mais
   repart de zero apres une coupure. Le cache est reutilise si la taille est bonne.
9. **Pas de concurrence** : les shards sont traites sequentiellement. Le RPC agent
   peut paralleliser les fetches, pas ce module.
10. **Index global incomplet** : ne pas utiliser `txs/index.json` pour la
    couverture ; interroger les index journaliers.
11. **Licence SolArchive** : CC BY 4.0, attribution requise si les donnees sont
    redistribuees.
12. **`--limit`** : echantillon deterministe depuis l'ajout du `ORDER BY`, mais non
    representatif statistiquement. Verifier `totals.truncated_by_limit`.
13. **Memoire** : les lignes sont accumulees avant l'ecriture des partitions
    journalieres. Pour un backfill massif, lancer le script par fenetres d'un jour
    (ou ajouter un writer incremental) afin de borner la RAM au nombre de matchs
    d'une journee.

## 8. Integration avec les agents RPC et decodage

### Agent RPC

Entree recommandee :

```text
<output>/signatures/part-*.parquet
```

- Une ligne par signature ; utiliser `signature` comme cle de cache.
- Filtrer `success IS TRUE` si seules les transactions executables sont utiles.
- Conserver `block_slot`, `block_timestamp`, `day` pour le partitionnement et les
  controles de coherence.
- Pour les transactions multi-pools, ne pas fetcher une fois par pool : la table
  `signatures` les a deja regroupees. La table `pool_signatures` fournit le mapping
  si le decodage a besoin des pools candidates.

### Agent decodage

Entree recommandee :

```text
<output>/pool_signatures/part-*.parquet
```

- Joindre sur `signature` avec les transactions RPC.
- Utiliser `pools` (pas seulement `pool`) pour verifier les comptes de pool des
  instructions DLMM decodees.
- Une instruction peut concerner une pool differente de `pool` primaire ; le
  decodage doit mapper chaque instruction a sa pool via ses comptes.
- Les bin IDs, `active_id`, les evenements swap/add/remove/claim et les positions
  doivent venir des instructions/IDL, pas de cette table.
- Les transactions `failed` ne modifient pas l'etat ; les exclure de la
  reconstruction, sauf etude dediee.

### Contrat de jointure

```text
pool_signatures.(signature, pool)  ->  RPC getTransaction(signature)
                                  ->  decode IDL DLMM
                                  ->  evenements normalises par (signature, pool, ix_path)
```

`signature` est la cle primaire stable. `(signature, pool)` est la cle du mapping
source. `block_timestamp` est en secondes Unix UTC, comme les champs
`window_start`/`window_end` du manifest `selected_dataset`.

## 9. Commandes utiles

```bash
PY=/home/legrandmonarqque/mg2/bin/python

# Lister sans telecharger (recommande avant tout scan)
$PY scripts/indexer/source_signatures.py \
  --start 2025-12-01 --end 2025-12-01 --dry-run --max-files-per-day 1

# Un shard, 100 lignes, cache local
$PY scripts/indexer/source_signatures.py \
  --start 2025-12-01 --end 2025-12-01 \
  --max-files-per-day 1 --limit 100 \
  --output runs_agent/solarchive_signatures \
  --cache-dir runs_agent/cache

# Echantillon local reel deja present dans le workspace
$PY scripts/indexer/source_signatures.py \
  --input runs_agent/samples/solarchive_2025-12-01_htvjz_100.parquet \
  --pools HTvjzsfX3yU6BUodCjZ5vZkUrAxMDTrBs3CJaq43ashR \
  --start 2025-12-01 --end 2025-12-01 \
  --output runs_agent/samples_out --format both --overwrite

# Tests
$PY -m pytest tests/test_indexer_source.py -q
```

## 10. Sorties de demonstration conservees

| Chemin | Contenu |
|---|---|
| `runs_agent/samples/solarchive_2025-12-01_htvjz_100.parquet` | 100 transactions reelles SolArchive (177 Ko). |
| `runs_agent/real_probe/` | Sortie du scan reel d'un shard avec les 115 pools (100 lignes, 93 signatures). |
| `runs_agent/samples_out/` | Sortie Parquet + JSONL sur l'echantillon local. |

Le shard SolArchive complet de 503 Mo a ete supprime apres mesure pour ne pas
alourdir le workspace ; l'index journalier en cache et l'echantillon de 177 Ko
suffisent a rejouer les tests locaux.

## 11. Points ouverts / prochaines etapes

1. Brancher `indexer_rpc` sur `signatures/` et verifier le taux de transactions
   reellement decodables (le filtre `accounts` peut inclure des faux positifs).
2. Brancher `indexer_decode` sur `pool_signatures/` et mesurer le taux de mapping
   instruction -> pool, notamment pour les transactions multi-pools.
3. Pour 2026, choisir une source : RPC cible `getSignaturesForAddress` par pool,
   datastore.sh latest month, ou collecte forward. SolArchive seul est insuffisant.
4. Si un scan massif est lance, ajouter un parallelisme controle par shard et une
   reprise partielle (offset HTTP / telechargement reprenable), puis mesurer le
   cout par jour.
5. Valider sur les 3 fenetres couvertes (`Fartcoin`, `GIGA`, `xSOL`) que le filtre
   retrouve bien les swaps attendus apres decodage RPC.
