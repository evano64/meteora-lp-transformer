# Rapport agent `indexer_rpc`

## Statut

Termine. Le fetcher de transactions Solana est implemente, teste et documente.
Aucun fichier coeur n'a ete modifie.

Fichiers ecrits (perimetre respecte) :

| Fichier | Role |
|---|---|
| `meteora_lp/indexer/rpc.py` | client JSON-RPC, retry/backoff, rate-limit, cache, concurrence |
| `scripts/indexer/fetch_transactions.py` | CLI de backfill, lecture entree, ecriture JSONL/Parquet, reprise |
| `tests/test_indexer_rpc.py` | 37 tests (serveur HTTP mocke, fixtures generees) |
| `AGENT_REPORT.md` | ce rapport |

Les repertoires `meteora_lp/indexer/` et `scripts/indexer/` ont ete crees.
Aucun `__init__.py` n'a ete ajoute : `meteora_lp.indexer` fonctionne comme
package namespace Python 3 et l'ajout d'un `__init__.py` appartient au
coordinateur lors de l'integration.

## Interface d'entree

Formats acceptes : `.parquet`, `.pq`, `.jsonl`, `.ndjson`, `.json`
(JSON Lines ; un tableau JSON est refuse avec un message explicite).

Colonnes requises (lues par nom, les autres colonnes sont ignorees) :

| Colonne | Type attendu | Contrainte |
|---|---|---|
| `signature` | string base58 | non vide ; cle de cache et d'appel RPC |
| `pool` | string / null | adresse du pool Meteora, recopiee telle quelle |
| `block_slot` | int64 / null | converti en entier ; fallback sur `tx.slot` si null |
| `block_timestamp` | int64 / null | epoch secondes ; fallback sur `tx.blockTime` si null |

Comportement :

- une signature repetee dans l'entree (par exemple deux pools pour une
  transaction multi-pool) n'est appelee qu'une fois sur le RPC ;
- chaque ligne d'entree dont la signature a un resultat (cache ou fetch du
  run) produit une ligne de sortie : le mapping `signature -> pool` est donc
  preserve, y compris si la transaction touche plusieurs pools ;
- `--limit N` limite le nombre de **nouvelles signatures reseau** traitees
  dans l'execution. Les hits de cache ne comptent pas, ce qui permet
  d'avancer par lots (`--limit 10000`, relancer, etc.). `--limit 0` ne fait
  aucun appel reseau et reconstruit la sortie depuis le cache ;
- les signatures deja presentes dans la sortie sont ignorees (reprise) ;
  `--retry-errors` retente celles dont la ligne porte une erreur.

## Interface de sortie

Formats : JSONL (`.jsonl`, `.ndjson`, `.json`) ou Parquet (`.parquet`, `.pq`).
Colonnes, dans l'ordre :

| Colonne | JSONL | Parquet |
|---|---|---|
| `signature` | string | `string` non null |
| `pool` | string / null | `string` nullable |
| `block_slot` | int / null | `int64` nullable |
| `block_timestamp` | int / null | `int64` nullable |
| `tx` | objet JSON brut de `getTransaction` / null | **chaine JSON** / null |
| `error` | string / null | `string` nullable |
| `fetched_at` | ISO-8601 UTC (`...Z`) | `string` |

`tx` est le `result` brut de `getTransaction`, sans transformation : il contient
`slot`, `blockTime`, `version`, `transaction`, `meta` (dont `err`, `logMessages`,
`innerInstructions`, `loadedAddresses`). En Parquet, `tx` est serialise en JSON
compact pour conserver un schema stable : les transactions ont des champs
optionnels heterogenes et un struct Parquet varierait d'un lot a l'autre.
Exemple de lecture :

```python
import json
import pyarrow.parquet as pq

for row in pq.read_table("transactions.parquet").to_pylist():
    tx = json.loads(row["tx"]) if row["tx"] is not None else None
```

Valeurs de `error` :

| Valeur | Signification |
|---|---|
| `null` | transaction recuperee (meme si elle a echoue on-chain) |
| `not_found` | `getTransaction` a retourne `null` (signature inconnue, purge, mauvais cluster) |
| `unsupported_transaction_version` | le noeud refuse la version demandee |
| `rpc_error: ...` | erreur HTTP/JSON-RPC apres epuisement des retries |
| `unexpected: ...` | exception non prevue (bug ou reponse aberrante) |

Une transaction echouee on-chain a `error = null` et `tx.meta.err != null`.
Elle est comptee dans `onchain_failed` ; le decodeur pourra la filtrer.

`fetched_at` est l'heure de recuperation d'origine : une ligne relue depuis le
cache conserve son timestamp, ce qui permet de dater la collecte.

## Commandes

```bash
export SOLANA_RPC_URL='https://votre-fournisseur/?api-key=...'

# Backfill JSONL, 5 req/s, 8 workers, par lots de 10 000
/home/legrandmonarqque/mg2/bin/python scripts/indexer/fetch_transactions.py \
    --input runs_agent/indexer/signatures.parquet \
    --out runs_agent/indexer/transactions.jsonl \
    --cache-dir runs_agent/indexer/cache \
    --rps 5 --workers 8 --limit 10000

# Reprise : relancer exactement la meme commande (le cache et la sortie evitent
# les appels deja faits), puis augmenter --limit ou l'enlever.
/home/legrandmonarqque/mg2/bin/python scripts/indexer/fetch_transactions.py \
    --input runs_agent/indexer/signatures.parquet \
    --out runs_agent/indexer/transactions.jsonl \
    --cache-dir runs_agent/indexer/cache \
    --rps 5 --workers 8 --limit 50000

# Sortie Parquet compressee, transactions versionnees v0 (defaut)
/home/legrandmonarqque/mg2/bin/python scripts/indexer/fetch_transactions.py \
    --input signatures.jsonl --out runs_agent/indexer/transactions.parquet \
    --rps 20 --workers 16

# Retenter les lignes en erreur (les succes deja en sortie ne sont pas rappeles)
/home/legrandmonarqque/mg2/bin/python scripts/indexer/fetch_transactions.py \
    --input signatures.jsonl --out transactions.jsonl --retry-errors

# Reconstruire la sortie depuis le cache sans aucun appel reseau
/home/legrandmonarqque/mg2/bin/python scripts/indexer/fetch_transactions.py \
    --input signatures.jsonl --out transactions.jsonl --limit 0

# Forcer un refetch (ignorer la lecture du cache). Les signatures deja en
# sortie restent ignorees : utiliser une sortie vierge, et eventuellement
# --limit pour ne rafraichir qu'un sous-ensemble (seules les signatures
# effectivement retraitees sont ecrites).
/home/legrandmonarqque/mg2/bin/python scripts/indexer/fetch_transactions.py \
    --input signatures.jsonl --out transactions_v2.jsonl --refresh --limit 1000

# Encodage compact / commitment finalise / legacy uniquement
... --encoding base64 --commitment finalized
... --max-version none

# Ecrire le resume JSON dans un fichier
... --stats-out runs_agent/indexer/stats.json
```

Options principales :

| Option | Defaut | Effet |
|---|---|---|
| `--rps` | `5` | debit global (retries inclus) ; `0` = illimite |
| `--workers` | `8` | threads ; ne permet jamais de depasser `--rps` |
| `--limit` | aucun | max de nouvelles signatures reseau |
| `--max-retries` | `5` | tentatives supplementaires (total = 6) |
| `--timeout` | `30` | timeout HTTP en secondes |
| `--backoff-base` / `--backoff-max` | `0.5` / `30` | backoff exponentiel en secondes |
| `--retry-jitter` | `0.25` | jitter relatif du backoff |
| `--encoding` | `json` | `json` ou `base64` |
| `--commitment` | `confirmed` | `processed`, `confirmed`, `finalized` |
| `--max-version` | `0` | version max supportee ; `none` = legacy seul |
| `--cache-negative-ttl` | `86400` | duree du cache `not_found` ; `0` desactive |
| `--no-cache` | off | pas de cache ; resultats gardes en memoire |
| `--retry-errors` | off | retente les lignes en erreur |
| `--fail-on-error` | off | code 2 si au moins une erreur dans l'execution |

Codes de sortie : `0` succes, `1` erreur de configuration/entree, `2` avec
`--fail-on-error` et au moins un echec, `130` interruption (Ctrl-C).

Le resume de fin est ecrit sur **stdout** en une ligne JSON ; les logs vont sur
stderr. Exemple de champs : `input_rows`, `unique_signatures`,
`skipped_existing`, `cached_hits`, `pending`, `attempted`, `fetched_ok`,
`fetched_error`, `not_found`, `unsupported_version`, `onchain_failed`,
`written_rows`, `deferred`, `output_rows_total`, `http_requests`,
`http_retries`, `http_errors`, `rate_limit_waits`, `elapsed_s`.

## Resolution de l'URL RPC

Aucun secret n'est code en dur. Ordre :

1. `--rpc-url` (deconseille : visible dans `ps` et l'historique shell) ;
2. variable `SOLANA_RPC_URL` ;
3. fichier pointe par `SOLANA_RPC_URL_FILE` ;
4. fichiers projet : `.rpc_url`, `rpc_url.txt`, `.solana_rpc_url`,
   `config/rpc_url.txt`, `.env`, `rpc.env` ;
5. `~/.config/solana/cli/config.yml` (`json_rpc_url`).

Les fichiers projet et la config Solana acceptent une URL brute, `KEY=VALUE` ou
du YAML. Une variable d'environnement definie mais invalide leve une erreur
explicite (pas de fallback silencieux). L'URL n'est jamais loggee en clair :
`redact_url()` ne garde que schema + hote + port.

## Architecture et robustesse

`meteora_lp/indexer/rpc.py` :

- `RpcConfig` : URL, timeout, retries, backoff, jitter, rps, commitment,
  `maxSupportedTransactionVersion`, encodage. L'empreinte du cache inclut URL,
  encodage, commitment et version max, mais pas les reglages de performance.
- `RateLimiter` : intervalle minimal global `1/rps` entre deux **tentatives**
  (retries inclus). `--workers` augmente la concurrence mais ne contourne pas
  le debit global.
- `SolanaRPCClient` : POST JSON-RPC sans session partagee, compteurs
  thread-safe. Retry sur HTTP 408/425/429/500/502/503/504, codes JSON-RPC
  `-32429` (rate limit), `-32603` (interne), `-32005` (noeud en retard), et
  messages transitoires (`timeout`, `rate limit`, `try again`, etc.).
  Pas de retry sur 401/403, `invalid params`, `not found`, ou version non
  supportee. Backoff `min(backoff_max, backoff_base * 2^(n-1))` + jitter ;
  `Retry-After` est respecte puis plafonne par `backoff_max`.
- `get_transaction` transmet toujours `maxSupportedTransactionVersion` (0 par
  defaut) pour accepter les transactions versionnees v0 ; `none` omet
  l'option. L'encodage `base64` reduit la bande passante mais laisse
  `transaction = [data, "base64"]`.
- `TransactionCache` : un fichier JSON atomique par signature, sharde sur les
  2 premiers caracteres. Ecriture via fichier temporaire + `os.replace`.
  Entree invalide/corrompue ignoree. Les succes et, si active, les `not_found`
  sont caches avec TTL ; les erreurs reseau transitoires ne sont **jamais**
  figees et sont retentees a la prochaine execution.
- `TransactionFetcher` : cache-first, concurrence bornee
  (`workers * 4` futures au plus), resultats yielded a l'arrivee. Une exception
  sur une signature devient une ligne d'erreur, elle ne tue pas le batch.

`scripts/indexer/fetch_transactions.py` :

- lecture Parquet par lots (`iter_batches`, 100 000 lignes) ou JSONL streaming ;
- deduplication des appels RPC, mais conservation de toutes les lignes
  d'entree (pools multiples) ;
- ecriture JSONL append + flush par lot, avec tolerance d'une derniere ligne
  partielle apres un kill ;
- ecriture Parquet en parties, fusionnees en fin d'execution dans un fichier
  unique via un temporaire puis `os.replace`. Une partie laissee par une
  interruption est relue et fusionnee au run suivant ;
- Ctrl-C : arret des soumissions, drain des requetes en cours, ecriture des
  resultats deja en cache, puis sortie 130.

Choix de reprise importants :

- une signature presente dans la sortie est consideree faite, **y compris si
  sa ligne porte une erreur** ; utiliser `--retry-errors` pour la retenter ;
- `--retry-errors` ignore le cache pour les signatures effectivement
  retentees et ne reecrit que celles qui ont ete traitees ; une signature
  differee par `--limit` conserve son ancienne ligne d'erreur, sans doublon ;
- un `not_found` est cache 24 h par defaut. Si un fournisseur indexe la
  transaction avec du retard, relancer avec `--retry-errors` : le cache est
  ignore pour ces signatures. Ajouter `--cache-negative-ttl 0` pour ne pas
  recacher un nouveau `not_found`.

## Tests

Commande exacte :

```bash
cd /tmp/opencode/lp_agents/indexer_rpc
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_indexer_rpc.py -q
```

Resultat : **37 passed in ~14 s** (pytest 9.2.0, Python 3.12, venv `mg2`).

Aucun appel reseau externe : un `ThreadingHTTPServer` local repond aux POST
JSON-RPC. Couverture :

1. resolution d'URL (priorite, env, fichier, config Solana, `.env`) et
   redaction des secrets ;
2. rate-limiter (espacement exact, compteur, desactivation) ;
3. client : JSON, base64, `maxSupportedTransactionVersion`, `null`,
   retry 429/`Retry-After`, retry `-32005`, erreur non retryable, epuisement
   des retries, 401 sans retry ;
4. cache : hit sans reseau, timestamp preserve, entree corrompue ignoree,
   fingerprint lie a l'encodage, TTL des negatifs, erreur reseau non cachee,
   `not_found` cache ;
5. concurrence : 12 signatures, 4 workers, reponses serveur bien toutes
   recuperees ;
6. mapping `unsupported_transaction_version` ;
7. script JSONL : colonnes exactes, `tx` objet, `not_found`, erreur on-chain,
   `fetched_at`, resume par `--limit`, deduplication multi-pool, `--retry-errors`,
   limite sans doublon, reconstruction cache-only (`--limit 0`), `--no-cache`,
   `--refresh`, code 2 avec `--fail-on-error`, ligne JSONL partielle toleree ;
8. Parquet : entree Parquet, sortie Parquet (`tx` chaine JSON), fusion d'une
   partie issue d'une interruption simulee, absence de `.parts` apres fusion ;
9. validation : colonnes manquantes, signature vide, entier invalide,
   extension de sortie inconnue, config RPC invalide.

## Limites de rate-limit

Les chiffres dependent du fournisseur, de l'offre et de l'IP. Ordres de
grandeur utiles :

- RPC public `api.mainnet-beta.solana.com` : souvent ~10 req/s par IP, avec
  des 429 et des methodes plus contraintes ; le projet a mesure environ
  **1 000 signatures en 298 s, soit ~3,4 req/s** dans un backfill
  `getSignaturesForAddress` (INDEXER_DATA_PLAN.md). `getTransaction` est du
  meme ordre. Le defaut `--rps 5` est volontairement conservateur.
- Fournisseurs dedies : 10 a 200+ req/s selon le plan. `--workers` ne sert
  qu'a masquer la latence ; le token bucket global reste la limite.
- Chaque retry consomme une requete et repart dans le debit. Compter +5 a +15 %
  de requetes en regime nominal, davantage en cas d'incident fournisseur.
- `getTransaction` est un appel HTTP par signature : pas de batch JSON-RPC
  dans ce module. Pour 1 M de transactions, c'est 1 M de POST (+ retries).
- Un `--rps` trop haut provoque des 429 en chaine : le backoff les absorbe,
  mais le debit effectif s'effondre. Augmenter progressivement (5 -> 10 -> 20)
  et surveiller `http_errors` / `rate_limit_waits`.
- Les noeuds publics ont une **fenetre d'historique limitee** (souvent quelques
  jours/epochs). Un backfill ancien exige un fournisseur archival (Helius,
  Triton, QuickNode avec add-on) ou les tables decodees datastore.sh. Sans
  cela, `getTransaction` retourne `null` (=> `not_found`).

Duree theorique (hors retries) :

| Volume | 3,4 req/s | 5 req/s | 10 req/s | 50 req/s | 200 req/s |
|---|---:|---:|---:|---:|---:|
| 1 M tx | 81,7 h | 55,6 h | 27,8 h | 5,6 h | 1,4 h |
| 5,8 M tx (GTA6) | 473,9 h (~19,7 j) | 322,2 h | 161,1 h | 32,2 h | 8,1 h |

Avec 10 % de retries, multiplier par 1,1. Le temps reel est aussi borne par
la latence du fournisseur et par les limites de connexion.

## Cout RPC

Ordres de grandeur, a verifier sur la grille tarifaire du fournisseur :

- **Credits** : `getTransaction` coute souvent 1 credit, parfois 2 a 5 selon
  le fournisseur (la reponse est volumineuse). 1 M de transactions = environ
  1 M de credits, +5 a 15 % de retries. A ~5 $/M de credits (ordre de grandeur
  des offres type Helius Developer/Business), 1 M tx coute ~5-6 $ ; 5,8 M tx
  coute ~30-35 $. Le RPC public est gratuit mais lent, sans historique long et
  sans garantie de disponibilite.
- **Bande passante** : une transaction JSON complete fait souvent 2 a 6 Ko
  (logs/meta inclus). 1 M tx = 2 a 6 Go ; 5,8 M = 12 a 35 Go. `--encoding
  base64` reduit generalement de 20 a 40 % la taille de la reponse, mais ne
  change ni le nombre de credits ni le nombre de requetes.
- **Stockage** : le cache duplique la transaction et la sortie. Compter
  ~5 Ko/tx en JSONL, donc ~5 Go par million pour la sortie et autant pour le
  cache (10 Go/M au total) ; Parquet compresse tombe plutot a 1-2 Go/M, soit
  ~6-7 Go/M avec le cache. 5,8 M tx : prevoir ~50-60 Go en JSONL+cache, ou
  ~35-40 Go en Parquet+cache. Prevoir de la marge et un filesystem avec assez
  d'inodes (un fichier de cache par signature).
- **Memoire** : le streaming ne charge pas les transactions ; seules les
  signatures uniques et les ensembles de reprise sont en memoire (plusieurs
  centaines de Mo pour 1 M de signatures). `--no-cache` garde les transactions
  du run en memoire : acceptable pour quelques milliers, deconseille au-dela.
- **Optimisation** : le cache evite de payer deux fois une signature ; la
  reprise par lots (`--limit`) permet de repartir sans perdre le travail ;
  `base64` reduit la facture reseau mais exige un decodage aval.

## Integration avec les autres agents

Ordre recommande : `indexer_source` -> `indexer_rpc` -> `indexer_decode` ->
`indexer_state`.

- `indexer_source` fournit la table `signature, pool, block_slot,
  block_timestamp` (Parquet ou JSONL).
- `fetch_transactions.py` produit `transactions.parquet` ou
  `transactions.jsonl`.
- `indexer_decode` lit `tx` (objet en JSONL, `json.loads(row["tx"])` en
  Parquet) et peut joindre sur `signature` + `pool`.
- Les transactions on-chain echouees sont conservees avec `error = null` :
  `indexer_decode` doit filtrer `tx["meta"]["err"] is not None` s'il ne veut
  que les executions reussies.

Utilisation programmatique minimale :

```python
from meteora_lp.indexer.rpc import (
    RpcConfig,
    SolanaRPCClient,
    TransactionCache,
    TransactionFetcher,
    resolve_rpc_url,
)

config = RpcConfig(url=resolve_rpc_url(), rps=5.0)
client = SolanaRPCClient(config)
cache = TransactionCache("runs_agent/indexer/cache", config=config)
fetcher = TransactionFetcher(client, cache, workers=8)

for result in fetcher.fetch_many(signatures):
    if result.ok:
        tx = result.tx
    else:
        print(result.signature, result.error)
```

`pyarrow` est deja present dans le venv `mg2`, mais il n'est pas declare dans
`pyproject.toml` : l'ajouter aux dependances du projet lors de l'integration si
la sortie Parquet doit etre disponible dans un environnement neuf. Les sorties
JSONL et le client RPC ne dependent que de la bibliotheque standard.

`fetch_many` rend les resultats dans l'ordre d'arrivee, pas dans l'ordre
d'entree. Le cache est thread-safe (ecritures atomiques par signature) et peut
etre partage entre plusieurs executions sequentielles ; il n'y a pas de verrou
inter-processus pour deux backfills simultanes sur le meme cache.

## Limites connues / non-objectifs

- Pas de batch JSON-RPC, pas de `getSignaturesForAddress`, pas de failover
  automatique entre fournisseurs, pas de verification de signature/checksum.
- Le cache est un fichier par signature : 1 M de transactions = 1 M de petits
  fichiers. Un cache SQLite serait plus econome en inodes mais n'a pas ete
  implemente (hors perimetre).
- `--retry-errors` ajoute une nouvelle ligne a la sortie existante (l'ancienne
  ligne d'erreur est conservee). Un consommateur doit dedupliquer par
  `signature` en gardant la ligne au `fetched_at` le plus recent, ou repartir
  d'une sortie vierge.
- `--refresh` ignore le cache en lecture et n'ecrit que les signatures
  effectivement retraitees dans l'execution ; il n'efface pas les lignes deja
  presentes dans la sortie. Pour un vrai refetch complet, utiliser un nouveau
  fichier de sortie (et eventuellement `--limit` par lots).
- Le script ne decode pas les instructions DLMM et ne devine pas le `pool`
  depuis la transaction : le mapping vient de l'entree, comme prevu.
- Les timestamps sont ceux de l'entree (epoch secondes), avec fallback sur la
  transaction ; aucune conversion de fuseau.
- Le taux de succes depend fortement de la fenetre d'historique du noeud :
  un `not_found` sur une vieille transaction n'est pas un bug du fetcher.
- Le fingerprint du cache inclut l'URL RPC complete : faire tourner une cle API
  invalide le cache et provoque un refetch. C'est volontaire pour ne jamais
  melanger deux clusters ; le hash est stocke, pas l'URL en clair.
- La reprise relit la sortie pour connaitre les signatures deja faites, puis
  l'entree une seconde fois pour ecrire les lignes : cout O(taille des
  fichiers), negligeable devant le cout RPC, mais visible sur des millions de
  lignes. Pour 1 M de signatures, prevoir plusieurs centaines de Mo de RAM
  (ensembles de signatures).
- Pas de tests contre un vrai mainnet (pas de secret, pas de cout) ; les tests
  utilisent exclusivement le serveur mocke et des fixtures generees.
