# Dashboard de progression

URL locale :

```text
http://127.0.0.1:8080
```

Base :

```text
runs/data_2025/progress.sqlite
```

## Vue hiérarchique

Le dashboard montre l’avancement à quatre échelles :

```text
Global
  └── Pool
        └── Jour (étape)
              └── Bloc / slot
                    └── Dernier event décodé
```

### 1. Global

- pools complétés / 4 000 ;
- pools en cours ;
- pools en attente ;
- erreurs ;
- progression globale ;
- espace disque `/data/meteora`.

### 2. Pool

- pool en cours ;
- jours validés / jours total ;
- fraction du jour en cours incluse dans la barre ;
- signatures ;
- transactions ;
- étape courante.

Exemple :

```text
LIBRA-SOL
0 / 46 jours · jour 70 %
```

### 3. Jour (étape)

Le jour est découpé en étapes :

```text
signatures → fetch → decode → aggregate → validate → done
```

La barre indique l’étape, pas le nombre de slots du jour.

Exemple :

```text
decode · 970 tx · 869 ev
```

### 4. Bloc / slot

- slot courant ;
- transactions cibles ;
- transactions matchées ;
- events décodés ;
- Mo lus ;
- statut.

Exemple :

```text
9 / 9 tx
```

### 5. Dernier event

Affiche le dernier event décodé :

```text
swap 13jW1a4x in=53140818 out=156020374
```

## Pourcentages

Le dashboard affiche maintenant des pourcentages à deux décimales.

### Lot en cours

```text
lot % = slots traités / slots du lot × 100
```

C'est le pourcentage qui bouge pendant un run : 12,34 %, 43,12 %, 87,50 %, etc.

### Pool

```text
pool % = (jours validés + couverture partielle du jour / 86400) / jours total × 100
```

Exemple : 1 heure traitée sur une pool de 46 jours.

```text
3600 / 86400 = 0,0417 jour
0,0417 / 46 = 0,0906 %
```

La pool affiche donc **0,09 %** après une heure. Pour voir **43,12 %** au niveau pool, il faut avoir traité environ **19,8 jours**.

### Global

```text
global % = pools complétés / 4 000 × 100
```

## Ressources PC

Le dashboard affiche aussi :

- CPU ;
- RAM ;
- SSD système ;
- HDD dataset.

Pendant un run, le CPU reste bas (16–48 %) car le pipeline est limité par le réseau : les blocs arrivent à ~70–77 Mo/s depuis Old Faithful.

## Tables live

### Workers en direct

Une ligne par worker :

```text
worker · slot · étape · tx matchées / cibles · events · Mo · statut
```

### Derniers blocs traités

Les 30 derniers blocs :

```text
heure · slot · tx · events · Mo · durée · statut
```

## Mise à jour

Le fetcher de blocs met à jour :

- `pool_days` : signatures, tx, events, slots, octets, étape ;
- `workers` : état courant de chaque slot ;
- `recent_batches` : 500 derniers blocs ;
- `pools` : agrégats par pool.

Le dashboard poll `/api/status` toutes les 2–3 secondes.

## Lancer le dashboard

```bash
python scripts/dataset_dashboard.py \
  --db runs/data_2025/progress.sqlite \
  --host 127.0.0.1 --port 8080
```

## Lancer un batch qui alimente le dashboard

```bash
python scripts/fetch_blocks_pilot.py \
  --signatures runs/data_2025/helius_pilot/signatures.jsonl \
  --out /data/meteora/state/hierarchy_demo \
  --workers 16 --limit-slots 200 \
  --progress-db runs/data_2025/progress.sqlite \
  --pool 13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD \
  --day 2025-02-15
```

## État actuel de la démo

```text
LIBRA-SOL
200 slots
990 signatures cibles
970 transactions matchées
869 events
1,03 Go lus
étape decode
0 / 46 jours
```
