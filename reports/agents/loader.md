# Rapport agent `loader` — cache LRU, index compact et shards NumPy

## Resume

Le loader de `HardTokenDataset` a ete borne et instrumente :

- cache **LRU** borne en nombre d'entrees **et** en octets estimes
  (defaut `8` entrees / `64 Mio`, soit ~22 Mio observes par worker sur le
  dataset 30 Go) ;
- **index compact** des 24 820 fichiers (metadonnees seulement), mis en cache
  disque : premier chargement 0,83 s, chargements suivants 0,16 s, sans
  rescanner les fichiers ni reparser le manifest de 22 Mo. Le repertoire n'est
  jamais scanne : l'index part du manifest et ne fait les 24 820 `stat`
  qu'une seule fois (sauf `METEORA_LP_VERIFY_FILES=1`) ;
- **shards NumPy** optionnels, conversion exacte (entiers 128 bits compris) :
  30 Go de JSON -> ~9 Go de colonnes binaires, chargement aleatoire ~2,8x plus
  rapide que le parsing JSON ;
- statistiques hit/miss/evictions, octets caches, temps de parsing et RSS
  exposees par `HardTokenDataset.stats()` et par `scripts/bench_loader.py` ;
- comportement d'echantillonnage et splits **inchanges** (tests de non-regression
  cache actif/desactive et JSON/shards).

Le format JSON actuel reste la reference : les shards sont un format
additionnel, dans un repertoire separe, et le dataset JSON n'est jamais modifie.

Resultat principal sur `runs/synthetic_30gb` (1 000 tokens, 288 decisions) :

| Metrique | Ancien loader | JSON + index | Shards NumPy |
|---|---:|---:|---:|
| Construction du dataset | 535 ms | 0,16-0,18 s (index chaud ; 0,83 s au premier build) | 0,16-0,17 s |
| RSS apres construction | 108 Mio | 65,1 Mio | 65,2 Mio |
| Chargement d'un payload (lecture + parsing) | 21,7 ms | 19,7 ms (1,4 + 18,3) | 6,5 ms |
| `sample()` moyen | 25,3 ms | 27,2 ms | 13,8 ms |
| RSS apres 1 000 tokens | ~207 Mio (apres 40-140 tokens) | 90,6 Mio (+1,7) | 89,9 Mio (+1,3) |
| Rollout (chargement + simulation) | 62,5 ms | 60,9 ms | 52,2 ms |
| Cache | 32 entrees, ~100 Mio | 8 entrees, 22,0 Mio | 8 entrees, 21,9 Mio |

Le cache ne reduit pas le temps sur un tirage uniforme parmi 14 246 tokens
(hit rate ~0 %) : c'est normal, chaque episode tire un token different. Le cache
sert de **borne memoire** et accelere les jeux ou les tokens se repetent
(evaluation sur 115 tokens, sous-ensemble chaud). Le gain de debit vient des
**shards**.

Les lignes rollout/collecte du tableau precedent viennent de la comparaison
appariee JSON/shards (meme run) ; les sections detaillees donnent les runs
individuels, avec ~10 % de bruit sur la simulation selon la charge machine.
Le cout de `sample()` est domine par la generation des barres synthetiques et
le `MeanFieldFeeModel` (~7-8 ms), pas par le chargement ; l'ecart JSON
26-27 ms / ancien 25 ms est du bruit machine, pas une regression du loader.

## Fichiers

| Fichier | Statut | Contenu |
|---|---|---|
| `meteora_lp/loader.py` | ajoute | `LRUCache`, `TokenRecord`, index compact NPZ, sources JSON/shards, conversion, CLI |
| `meteora_lp/hard_env.py` | modifie | `HardTokenDataset` utilise l'index + le cache borne + detection shards ; `sample()` inchange |
| `meteora_lp/vec_env.py` | modifie | options `cache_entries`, `cache_bytes`, `index_dir`, `verify_files` transmises aux workers |
| `scripts/bench_loader.py` | ajoute | benchmark parsing, sampling, cache, RSS, rollout, comparaison JSON/shards |
| `tests/test_loader.py` | ajoute | 23 tests LRU, index, shards, memoire, datasets reel/synthetique |
| `runs_agent/bench_*.json` | sorties | resultats detailles des benchmarks |
| `runs_agent/shards/synthetic_30gb/` | sortie | shards du dataset 30 Go (~9 Go) |

Aucun fichier `env.py`, `ppo.py`, `model.py`, `runs/`, `models/`, `vendor/`
n'a ete modifie. Toutes les sorties sont dans `runs_agent/`.

## Reglages

### Variables d'environnement (utilisables sans toucher `ppo.py`)

| Variable | Defaut | Effet |
|---|---|---|
| `METEORA_LP_CACHE_ENTRIES` | `8` | nombre max de payloads en cache ; `0` desactive ; `-1` = pas de limite en nombre |
| `METEORA_LP_CACHE_BYTES` | `67108864` (64 Mio) | octets estimes max ; `0` desactive ; `-1` = pas de limite en octets |
| `METEORA_LP_INDEX_DIR` | `$XDG_CACHE_HOME/meteora_lp/loader_index` | repertoire de l'index compact ; `0`/`off` desactive |
| `METEORA_LP_VERIFY_FILES` | `0` | `1` = revalide l'existence des fichiers a chaque chargement d'index |

Les arguments explicites de `HardTokenDataset` / `VecEnv` / `LocalVecEnv`
priment sur les variables d'environnement. `cache_entries` et `cache_bytes`
sont resolus par `resolve_cache_limits` ; les deux ne peuvent pas etre infinis
en meme temps.

### API

```python
HardTokenDataset(
    path,
    train=True,
    max_fee_rate=None, min_tvl_usd=None, min_volume_24h=None,
    cache_entries=8, cache_bytes=64 * 1024**2,
    index_dir=AUTO_INDEX_DIR,   # objet sentinelle : cache standard ; None = desactive
    verify_files=None,
    source="auto",              # auto | json | shards
)
```

`HardTokenDataset` expose :

- `dataset.tokens` : liste de `TokenRecord` (champs du manifest) ;
- `dataset.payload_for(record)` : chargement avec cache, utile aux tests/outils ;
- `dataset.stats()` : `hits`, `misses`, `hit_rate`, `evictions`, `rejected`,
  `entries`, `bytes`, `max_entries`, `max_bytes`, `payload_loads`,
  `payload_load_mean_ms`, `index_source`, `index_seconds` ;
- `dataset.reset_stats()`, `dataset.close()`.

`LocalVecEnv` expose aussi `vec.dataset` (utile pour lire `stats()`), et ferme
le dataset dans `close()`.

### CLI

```bash
# Index compact (une fois par dataset ; 24 820 fichiers -> index NPZ de 12 Mo)
python -m meteora_lp.loader index \
  --dataset runs/synthetic_30gb --index-dir runs_agent/loader_index

# Inspection
python -m meteora_lp.loader info --dataset runs/synthetic_30gb
python -m meteora_lp.loader info --dataset runs_agent/shards/synthetic_30gb

# Conversion optionnelle en shards NumPy
python -m meteora_lp.loader convert \
  --dataset runs/synthetic_30gb --out runs_agent/shards/synthetic_30gb
```

## Benchmarks

Machine : 16 vCPU, 39 Go de RAM, NVMe, Python 3.12.3, NumPy 2.x.
Dataset : `runs/synthetic_30gb`, 24 820 fichiers, 32 212 364 348 octets
(30,0 Gio), splits `train=14 246`, `val=3 235`, `test=7 339`.
Avec les filtres de `train_general.py` (`max_fee_rate=0.03`,
`min_tvl_usd=15 000`, `min_volume_24h=500`) : **11 725 tokens train**.

### 1. Parsing JSON et sampling (1 000 tokens, 288 decisions)

```bash
/home/legrandmonarqque/mg2/bin/python scripts/bench_loader.py \
  --dataset runs/synthetic_30gb --samples 1000 --warmup 20 \
  --parse-files 30 --rollout-episodes 3 \
  --index-dir runs_agent/loader_index \
  --cache-entries 8 --cache-bytes 67108864 \
  --out runs_agent/bench_json_30gb.json
```

Resultats (`runs_agent/bench_json_30gb.json`) :

- index : 175,9 ms, 14 246 tokens, RSS 65,3 Mio apres construction ;
- parsing : 30 payloads, **18,32 ms** moyen (lecture 0,39 ms), **70,8 Mo/s** ;
- sampling : **26,61 ms/token** (mediane 26,08, p95 34,22), 37,6 tok/s ;
- cache : 0 hit / 1 000 miss, 1 000 evictions, 8/8 entrees, **22,0 Mio**/64 Mio ;
- chargements : 1 000 payloads, 19,08 ms moyen, **1,2 Gio** lus ;
- RSS : 88,9 Mio avant, 90,6 Mio apres, **croissance +1,7 Mio** sur 1 000
  tokens uniques, pic 90,6 Mio ;
- cache chaud (32 tokens repetes) : hit rate 21,2 %, 22,57 ms/token ;
- rollout : chargement 25,0 ms + simulation 31,0 ms = **56,0 ms**
  (loader 45 %) ;
- estimation collecte : 128 envs / 14 workers = **0,56 s par iteration**
  (hors forward/backward PPO).

### 2. Shards NumPy

```bash
/home/legrandmonarqque/mg2/bin/python -m meteora_lp.loader convert \
  --dataset runs/synthetic_30gb --out runs_agent/shards/synthetic_30gb

/home/legrandmonarqque/mg2/bin/python scripts/bench_loader.py \
  --dataset runs_agent/shards/synthetic_30gb --samples 1000 --warmup 20 \
  --parse-files 30 --rollout-episodes 3 \
  --cache-entries 8 --cache-bytes 67108864 \
  --out runs_agent/bench_shards_30gb.json
```

Conversion : **24 820 tokens**, **214 444 800 bougies**, **16 204 482 bins**,
**30,0 Gio** de JSON -> **8,79 Gio** de shards (**29,28 %**), **25,9 tok/s**,
**957,0 s** (~16 min). Le processus de conversion reste stable a ~100 Mio de
RSS.

Resultats (`runs_agent/bench_shards_30gb.json`, cache 8/64 Mio) :

- ouverture du dataset : 158,9 ms, 14 246 tokens, RSS 65,2 Mio ;
- chargement d'un payload : **8,49 ms** moyen (contre 18,15 ms de parsing JSON,
  plus 0,91 ms de lecture) ;
- sampling : **15,73 ms/token** (mediane 15,05, p95 23,55), 63,6 tok/s ;
- cache : 0 hit / 1 000 miss sur le tirage uniforme, 8/8 entrees, **21,9 Mio** ;
- RSS : 88,6 Mio avant, 89,9 Mio apres, **croissance +1,3 Mio** sur 1 000
  tokens uniques ;
- cache chaud (8 tokens repetes) : **100 % de hits**, 5,87 ms/token ;
- rollout : chargement 13,0 ms + simulation 32,6 ms = **45,6 ms** (loader 28 %) ;
- estimation collecte : **0,46 s par iteration** (128 envs / 14 workers).

Comparaison directe dans les deux sous-processus
(`runs_agent/bench_compare_30gb.json`, 1 000 tokens chacun, memes reglages) :

| Metrique | JSON + index | Shards | Gain |
|---|---:|---:|---:|
| ouverture du dataset | 182,0 ms | 168,0 ms | +8 % |
| chargement payload | 18,32 ms | 6,51 ms | **2,8x** |
| `sample()` | 27,18 ms | 13,80 ms | **2,0x** |
| sampling | 36,8 tok/s | 72,4 tok/s | **2,0x** |
| rollout | 60,91 ms | 52,23 ms | **1,17x** |
| collecte 128/14 | 0,61 s | 0,52 s | **1,17x** |
| RSS pic | 90,6 Mio | 89,9 Mio | ~identique |

Le rollout reste domine par la simulation (~34 ms), qui ne depend pas du
loader : c'est pourquoi le gain sur la collecte (1,17x) est plus faible que le
gain sur le parsing (2,8x).

Validation post-conversion sur le dataset complet : metadonnees identiques
pour les 14 246 tokens train, **30 payloads aleatoires exacts** (bougies et
entiers 128 bits x/y/supply) et **20 echantillons complets identiques** avec
`augment=True` (bars, `chute`, `MarketPath`, bins, frais, liquidite).

Test de fuite longue duree (`runs_agent/bench_shards_mem5000.json`, 5 000
tokens uniques, cache 8/64 Mio) : RSS 88,5 -> 90,2 Mio (**+1,7 Mio**), cache
8/8 entrees et 22,0 Mio, 4 995 evictions. La memoire ne depend pas du nombre de
tokens charges.

### 3. Dataset reel `runs/selected_dataset`

```bash
/home/legrandmonarqque/mg2/bin/python scripts/bench_loader.py \
  --dataset runs/selected_dataset --samples 1000 --warmup 40 \
  --parse-files 20 --rollout-episodes 3 \
  --cache-entries 32 --cache-bytes 268435456 \
  --index-dir runs_agent/loader_index \
  --out runs_agent/bench_real_1000.json
```

115 fichiers (106,7 Mio), 66 tokens train / 49 eval, cache 32 entrees :

- ouverture : 4,8 ms, RSS 34,1 Mio ;
- parsing : 12,28 ms moyen (86,6 Mo/s) ;
- sampling : **11,47 ms/token** (mediane 7,54, p95 24,78), 87,2 tok/s ;
- cache : **473 hits / 527 misses (47,3 %)**, 32/32 entrees, **73,9 Mio**/256 Mio ;
- RSS : 113,6 Mio avant, 137,9 Mio apres (le cache se remplit jusqu'a 32
  entrees ; plateau des 800 echantillons), pic 139,5 Mio ;
- cache chaud (16 tokens) : 100 % de hits, 4,21 ms/token ;
- rollout : chargement 8,7 ms + simulation 29,5 ms = **38,1 ms** (loader 23 %) ;
- estimation collecte : **0,38 s par iteration**.

Le dataset reel continue donc de fonctionner sans changement, avec un cache
plus grand (32 entrees) qui donne ~47 % de hits et divise par ~2 le cout de
chargement par rapport au JSON froid.

### 4. Cache chaud

Sur le dataset 30 Go, quand les tokens se repetent (sous-ensemble de 8 tokens,
cache 8/64 Mio), `bench_json_hot8.json` donne **100 % de hits** et
**5,14 ms/token** contre 24,26 ms en froid, soit ~4,7x. Avec 32 tokens repetes
et seulement 8 entrees en cache, le hit rate tombe a 21,2 % (comportement LRU
attendu).

Le cache n'accelere donc pas le tirage uniforme parmi 14 246 tokens (0 % de
hits, 1 000 evictions), mais il est efficace des que l'ensemble des pools est
petit ou repete : evaluation sur 115 tokens, fine-tuning sur quelques pools,
curriculum. C'est aussi et surtout une **borne memoire**.

### 5. Memoire multi-workers

Sonde `runs_agent/probe_vecenv_rss.py` (`VecEnv`, 8 envs, 4 workers,
cache 8/64 Mio, 20 pas) :

| Dataset | RSS par worker | Total 4 workers |
|---|---:|---:|
| JSON + index | 73 Mio | 292 Mio |
| Shards | 72-73 Mio | 289 Mio |

Les workers n'avaient rempli que 2 entrees de cache (2 envs/worker) ; avec
9-10 envs/worker en configuration 837k, le cache se remplit a 8 entrees
(+17 Mio), soit **~90 Mio/worker** et **~1,3 Go pour 14 workers**.

## Tests

```bash
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_loader.py -q
# 23 passed
/home/legrandmonarqque/mg2/bin/python -m pytest -q
# 405 passed, 3 skipped, 420 subtests passed
```

Couverture `tests/test_loader.py` :

- LRU : ordre d'eviction, hits/misses, borne en octets, entree surdimensionnee,
  cache desactive, limites via variables d'environnement ;
- dataset : rechargement cache, evictions, `verify_files` apres suppression,
  reconstruction d'index apres modification du manifest, corruption d'index ;
- filtres et splits : fichier manquant, `ath_close=0`, fee/tvl/volume,
  train vs val/test ;
- non-regression : echantillonnage identique cache actif/desactive (bars,
  `chute`, `path`, `real_bins`, frais, liquidite) ;
- memoire : `tracemalloc` stable sur 300 chargements avec cache borne ;
- shards : round-trip exact (bars et entiers 128 bits x/y/supply), detection
  automatique, splits, shard tronque rejete, `--overwrite` ;
- integration : `LocalVecEnv(env_kind="hard")` avec options de cache ;
- datasets reel (66 train / 49 eval) et synthetique (14 246 train, index reuse).

## Comportement inchange

- `sample()` consomme exactement les memes appels RNG qu'avant ; le cache ne
  consomme aucun alea. Le test comparatif cache actif/desactive verifie
  l'egalite des barres, du masque `chute`, du `MarketPath`, des bins et des frais.
- Les splits sont identiques : `train` = split `train`, eval = `val`+`test` ;
  le filtre `ath_close > 0` et l'existence des fichiers sont conserves.
- Le manifest reste la source de verite ; l'index compact ne fait que projeter
  les champs utiles. L'index disque est invalide par `(mtime_ns, size)` du
  manifest.
- Le fichier manifest historique (mode "fichier avec `bars` inline") reste
  supporte.

## Limites

- Sur un tirage uniforme parmi 14 246 tokens, le cache LRU a ~0 % de hits.
  Il ne faut pas attendre de gain de vitesse du cache seul : sa fonction est de
  borner la memoire. Les shards apportent le gain de debit.
- Les octets du cache sont **estimes** a partir de la forme des payloads
  (premiere bougie / premier bin), pas mesures par `tracemalloc` a chaque
  insertion. L'estimation est calibree (~2,8 Mo pour un fichier JSON de 1,3 Mo)
  et sert uniquement de plafond.
- L'index disque est invalide par le manifest, pas par une modification
  individuelle d'un fichier token. Pour un dataset modifie sans changement de
  manifest, utiliser `METEORA_LP_VERIFY_FILES=1` (ou supprimer l'index).
- La conversion en shards rejette les formats non canoniques : cles de bins
  non entieres, valeurs de bins non entieres, cles de bougies autres que
  `open/high/low/close/volume`, nom/pool du payload differents du manifest.
  Le format JSON reste disponible dans ces cas.
- Les shards occupent ~9 Go sur disque en plus des 30 Go JSON ; ils sont
  optionnels et peuvent etre supprimes/regeneres.
- Parquet n'a pas ete retenu : les colonnes NumPy binaires permettent un
  `np.fromfile(..., offset, count)` direct par token (~0,1 ms), sans le cout
  d'ouverture d'un fichier Parquet ni de gestion de row groups.
- Le temps PPO (forward/backward du transformer) n'est pas mesure ici ; les
  estimations de collecte ne concernent que le loader + la simulation.

## Reglages recommandes — entrainement 837k sur 30 Go

Modele 837 137 parametres (`d_model=128`, 4 couches, 4 tetes, FFN 512,
`ctx=64`, `decisions=288`) — c'est le "Petit" de `MODELS.md`.

### Preparation (une fois)

```bash
cd /home/legrandmonarqque/meteora-lp-transformer

# Index compact (~12 Mo, 0,8 s) : evite 14 parses concurrents du manifest de 22 Mo
python -m meteora_lp.loader index \
  --dataset runs/synthetic_30gb --index-dir runs_agent/loader_index

# Shards (~9 Go, ~16 min) : acces aleatoire rapide, JSON conserve
python -m meteora_lp.loader convert \
  --dataset runs/synthetic_30gb --out runs_agent/shards/synthetic_30gb
```

### Lancement

```bash
export METEORA_LP_CACHE_ENTRIES=8
export METEORA_LP_CACHE_BYTES=67108864      # 64 Mio
export METEORA_LP_INDEX_DIR=$PWD/runs_agent/loader_index

python scripts/train_general.py \
  --dataset runs_agent/shards/synthetic_30gb \
  --iterations 1000 --n-envs 128 --n-workers 14 \
  --d-model 128 --n-layers 4 --n-heads 4 --ff-dim 512 \
  --lr 2e-4 --ent-coef 0.003 \
  --max-fee-rate 0.03 --min-tvl 15000 --min-volume 500 \
  --out runs_agent/lp_837k_30gb --checkpoint-every 20
```

- `dataset_path` pointe directement sur le repertoire de shards : detection
  automatique via `loader.json`.
- Pour rester en JSON : `--dataset runs/synthetic_30gb` (meme commande) ;
  collecte ~0,61 s/iteration contre ~0,52 s avec les shards, memoire identique.
- `n_envs=128` / `n_workers=14` sur 16 vCPU laisse 2 coeurs au processus
  principal (PPO + dashboard).
- Filtres : 11 725 tokens train sur 14 246. Les retirer augmente la couverture
  mais inclut des pools a frais extremes / TVL faible.
- 1 000 iterations = 128 000 episodes, soit ~11 passages sur 11 725 tokens.
  Prevoir 1 500-2 000 iterations si la courbe de reward progresse encore ;
  `--checkpoint-every 20` permet de couper.
- Reprise : `--init-checkpoint models/petit_base.pt` (ou un checkpoint
  `runs_agent/lp_837k_30gb/latest.pt`) ; conserver `--lr 1e-4` en fine-tuning.

### Budget memoire estime (14 workers)

| Poste | Memoire |
|---|---:|
| Python + NumPy par worker | ~35 Mio |
| Index compact (14 246 records apres filtre) | ~25 Mio/worker |
| Cache LRU 8 x ~2,8 Mio | ~22 Mio/worker |
| **Total par worker** | **~85-100 Mio** |
| **14 workers** | **~1,2-1,4 Go** |
| Processus principal (torch + modele 837k + PPO) | ~0,5-1,5 Go |
| Page cache shards (optionnel, reclamable) | jusqu'a 9 Go |

Avec 39 Go de RAM, la marge est confortable. L'ancien cache de 32 payloads
(~100 Mio/worker, ~1,4 Go a 14 workers) n'est plus un risque.

### Debit attendu

- JSON + index : ~0,61 s de collecte par iteration (128 envs, 14 workers,
  288 pas), soit ~10 min de collecte pour 1 000 iterations, hors PPO.
- Shards : ~0,52 s par iteration, soit ~9 min de collecte pour 1 000
  iterations, hors PPO.
- Le PPO (4 epochs, minibatch 16 envs) s'ajoute ; le loader n'est alors plus
  le facteur dominant.

## Commandes de reproduction

```bash
cd /home/legrandmonarqque/meteora-lp-transformer

# Tests
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_loader.py -q
/home/legrandmonarqque/mg2/bin/python -m pytest -q

# Bench JSON
/home/legrandmonarqque/mg2/bin/python scripts/bench_loader.py \
  --dataset runs/synthetic_30gb --samples 1000 --warmup 20 \
  --index-dir runs_agent/loader_index --out runs_agent/bench_json_30gb.json

# Bench shards
/home/legrandmonarqque/mg2/bin/python scripts/bench_loader.py \
  --dataset runs_agent/shards/synthetic_30gb --samples 1000 --warmup 20 \
  --out runs_agent/bench_shards_30gb.json

# Comparaison directe (deux sous-processus, RSS non contaminee)
/home/legrandmonarqque/mg2/bin/python scripts/bench_loader.py \
  --dataset runs/synthetic_30gb \
  --compare runs_agent/shards/synthetic_30gb \
  --samples 1000 --index-dir runs_agent/loader_index \
  --out runs_agent/bench_compare_30gb.json

# Dataset reel
/home/legrandmonarqque/mg2/bin/python scripts/bench_loader.py \
  --dataset runs/selected_dataset --samples 1000 \
  --cache-entries 32 --cache-bytes 268435456 \
  --index-dir runs_agent/loader_index --out runs_agent/bench_real_1000.json
```

## Integration dans le coeur

Aucun patch de `ppo.py` n'est necessaire : `VecEnv` et `LocalVecEnv` lisent les
variables `METEORA_LP_CACHE_*` via `HardTokenDataset`.

Si le coordinateur veut exposer ces reglages en CLI dans `train_general.py` /
`ppo.py` (hors perimetre de cet agent), le patch minimal est :

1. ajouter `cache_entries`, `cache_bytes`, `index_dir` a `TrainConfig` ;
2. les passer a `VecEnv(...)` / `LocalVecEnv(...)` (les arguments existent
   deja dans `meteora_lp/vec_env.py`) ;
3. ajouter les trois `parser.add_argument` correspondants dans
   `train_general.py`.

En attendant, les variables d'environnement couvrent le besoin sans modifier le
coeur.
