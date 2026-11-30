# PROMPT — Récupération massive du dataset DLMM (version sans restrictions RPC)

> Prompt de mission réécrit. Il remplace la version « RPC public bridé » :
> plus de plafond global de requêtes, plus d'interdiction de parallélisme.
> La seule contrainte conservée est **l'exactitude des données**, qui n'est pas
> une restriction RPC. Les preuves et mesures sont dans
> `reports/PUBLIC_SOLANA_RPC.md`.

---

## 0. Contexte

Le pipeline Meteora DLMM récupère les transactions de pools ciblés en trois
étages :

```text
1. signatures  : getSignaturesForAddress(pool) -> {pool, signature, slot, block_time, ...}
2. fetch+decode: pour chaque signature cible -> récupérer la tx -> IdlDecoder -> events
3. run         : orchestration par (pool, jour), progression, Parquet final
```

Étage 1 déjà fait (fichiers `signatures.jsonl`, le `slot` est présent sur chaque
ligne). Le goulot est l'étage 2. La version actuelle fait **un `getBlock` par
slot** (~5–6 Mo) pour n'en extraire que 1–3 transactions utiles : ~2,24 Mo par
transaction cible. C'est ce qui coûte des téraoctets et des jours.

Objectif : récupérer **tout** le dataset (LIBRA 46 jours puis 4 000 pools),
**exactement**, le plus vite possible, en parallélisant massivement les appels
RPC.

---

## 1. Changement de doctrine

| Ancien prompt (bridé) | Nouveau prompt (ce document) |
|---|---|
| Respecter ~40 req/10 s **globalement** | Découvrir et exploiter le plafond **par (endpoint, IP)** |
| Une seule IP, un seul endpoint | **Pool d'endpoints × flotte d'IP**, tous en parallèle |
| Pas de requêtes parallèles | **Parallélisme agressif** (mais *paced* par IP) |
| `getBlock` par slot | **`getTransaction` par signature** (187× moins d'octets) |
| Backoff passif sur 429 | Backoff **adaptatif par endpoint** + bascule immédiate |
| « Ne pas surcharger le RPC » | « Saturer chaque quota au maximum, sans jamais perdre une tx » |

Ce qui **ne change pas** : chaque signature cible doit être récupérée, décodée
avec le décodeur de production, sans doublon ni event manquant. L'exactitude
n'est pas négociable.

---

## 2. Les six leviers (par ordre de gain)

### Levier 1 — `getTransaction` au lieu de `getBlock` (gain ~187×)

- Entrée : `(signature, slot)` déjà présent dans `signatures.jsonl`.
- Appel : `getTransaction(sig, {encoding:"json", maxSupportedTransactionVersion:0, commitment:"finalized"})`.
- Décodage : passer **la réponse JSON-RPC brute** (`{"result": {...}}`) à
  `IdlDecoder.decode_transaction_detailed(...)`. `_unwrap_transaction`
  (`decode.py:2008`) la déballe déjà. **Aucun changement de code du décodeur.**
- Repli : si `result` est `null` (endpoint sans historique), refaire ce slot en
  `getBlock` (chemin actuel) et décoder la tx trouvée par signature.
- Preuve : `equiv_test.py` → `ALL_SIGNATURES_IDENTICAL = True` sur 3 vraies
  signatures LIBRA. ~12 Ko/tx contre ~2,24 Mo/tx.
- **Nuance endpoint officiel** : la limite est par méthode (10 `getTransaction`
  vs 6 `getBlock` par fenêtre). Pour 4 000 pools, un `getBlock` sert K tx cibles
  (K=5–20) → `getBlock` peut être plus efficace **par IP** ; le `getTransaction`
  reste roi en bande passante (12 Ko vs 5,9 Mo) et pour les pools isolés.

### Levier 2 — Dédoublonner par signature (gain 15–35 %)

Une transaction peut toucher plusieurs pools ciblés (routeurs, CPI). Avant de
fetcher, construire un `set` global de signatures et ne récupérer chaque
signature **qu'une fois**, puis redistribuer les events vers tous les pools
concernés. Mesuré sur le pilote LIBRA : 5 000 signatures → 3 233 uniques (−35 %).

### Levier 3 — Pool d'endpoints, chacun avec son quota

Réutiliser `scripts/rpc_pool.py`. Chaque endpoint = service distinct = quota
distinct :

```text
- old-faithful-local   http://127.0.0.1:8899      (archive, pas de quota fournisseur)
- helius               $SOLANA_RPC_URL            (payant, archive)
- alchemy              $ALCHEMY_RPC_URL           (payant, archive)
- solana-official      https://api.mainnet-beta.solana.com   (~40 req/10 s / IP)
- vibe-station         https://public.rpc.solanavibestation.com (~0,5–1 req/s)
- tatum-public         https://solana-mainnet.gateway.tatum.io  (~3 req/s)
```

**Avant d'ajouter un endpoint**, vérifier qu'il sert bien l'historique 2025 :
un `getTransaction` sur un slot de février 2025 doit renvoyer un `result` non
nul. (`publicnode` échoue ce test : `result:null`.)

### Levier 4 — Multi-IP : le vrai « cheat »

Le quota de l'endpoint officiel est **par IPv4** (confirmé : PC et VPS lancés en
parallèle = 10 OK chacun, puis 429 chacun). Les headers donnent la vraie limite :

```text
getTransaction : x-ratelimit-method-limit: 10  -> ~1 req/s soutenu / IP
getBlock       : x-ratelimit-method-limit: 6   -> ~0,6 req/s soutenu / IP
x-ratelimit-rps-limit: 250 ; x-ratelimit-conn-limit: 40
```

Donc :

- obtenir N **IPv4** réelles (Hetzner « Additional IPv4 »/sous-réseau, ou N
  petits VPS) — **l'IPv6 ne marche pas** (endpoint IPv4-only) ;
- lier chaque worker à sa source (`source_address=(ip, 0)`) ;
- pace ~1 `getTransaction`/s par IP (~0,6 `getBlock`/s).

Capacité : **N IPs ≈ N tx/s** en `getTransaction` (100 IPs → 100 tx/s, 1,2 Mo/s
au total). En `getBlock`, chaque requête sert K tx (K=5–20 pour 4 000 pools) :
20 IPs ≈ 60–240 tx/s, mais 3,5 Mo/s par IP. **Tester 4–8 IPs du même /24 avant
d'acheter** (risque d'agrégation par ASN). Ne pas confondre « beaucoup de
threads » et « beaucoup d'IP » (voir anti-patterns).

### Levier 5 — Pacing, pas martelage

- 1–2 requêtes **en vol** par (endpoint, IP), pas 24.
- Token-bucket par endpoint au débit observé.
- Sur 429 : cooldown exponentiel **de cet endpoint uniquement**, bascule
  immédiate sur les autres.
- Sur `result:null` : ne pas réessayer en boucle ; marquer « fallback getBlock ».

Mesuré : 24 threads sur 3 endpoints = 398 × 429 pour 51 succès (0,48 tx/s).
Le pacing gagne.

### Levier 6 — Nœud local + endpoints payants en secours

- **Old Faithful ne gère pas `getTransaction` de façon fiable** (testé :
  `result:null` en 8–12 s). Sur le nœud local, garder `getBlock` groupé par slot ;
  le `getTransaction` ne vaut que pour les RPC publics/payants.
- Helius/Alchemy (clés en **variables d'environnement**, jamais dans un fichier
  versionné) pour absorber les pics et les trous.
- Le batch JSON-RPC ne multiplie **pas** le quota gratuit (mesuré) ; il ne sert
  que sur un endpoint payant facturé à la requête.

---

## 3. Architecture cible

```text
signatures.jsonl (tous pools, tous jours)
        │
        ▼
  dédoublonnage global par signature          ← levier 2
        │
        ▼
  file de signatures (producteur)
        │
        ├──► worker IP #1 ──► pool endpoints ──► getTransaction ──┐
        ├──► worker IP #2 ──► pool endpoints ──► getTransaction ──┤
        ├──► worker IP #N ──► pool endpoints ──► getTransaction ──┤
        │                                                        ▼
        │                                              IdlDecoder (production)
        │                                                        │
        │                          result:null ──► fallback getBlock(slot)
        │                                                        │
        ▼                                                        ▼
  progression (pool, jour)  ◄──────────────  events.jsonl + Parquet
  idempotent, reprise, vérif signatures_done == signatures_total
```

---

## 4. Règles d'exactitude (non négociables)

1. **Toute signature cible est récupérée.** À la fin d'un (pool, jour),
   `signatures_done == signatures_total`. Sinon le jour est marqué `error`, pas
   `complete`.
2. **Zéro doublon d'event.** Clé primaire `(signature, ix_path, event_type)`.
   Le dédoublonnage de signatures ne doit pas dupliquer les events ; redistribuer
   proprement vers chaque pool concerné.
3. **Décodage unique et officiel** : `IdlDecoder.decode_transaction_detailed`,
   `include_failed=True`. Pas de décodeur parallèle maison.
4. **Aucune perte silencieuse** : tout `result:null`, timeout ou erreur de
   décodage est compté, loggé, et re-tenté (fallback `getBlock` pour les null).
5. **Ordre stable** : tri final par `(timestamp, slot, tx_index, ix_path,
   signature, type)`.
6. **Reprise idempotente** : relancer un jour ne crée pas de doublons ; la
   progression est en base (`progress.py`), pas dans un fichier volatil.
7. **Pas de clé API dans un fichier versionné** ; uniquement `os.environ`.
8. **Ne pas toucher la production** (worker LIBRA VPS, `/data/meteora/final/`,
   base de progression prod) avant qu'un pilote 1 jour soit validé.

---

## 5. Implémentation de référence (fetch `getTransaction`)

Squelette à intégrer dans `scripts/fetch_blocks_pilot.py` (ou un nouveau
`fetch_tx_pilot.py`). Il réutilise `rpc_pool.RpcPool` et le décodeur de
production.

```python
import json, threading, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from meteora_lp.indexer.decode import IdlDecoder
from rpc_pool import RpcPool

_thread = threading.local()
def decoder() -> IdlDecoder:
    if not hasattr(_thread, "d"):
        _thread.d = IdlDecoder("vendor/dlmm-sdk/idls/dlmm.json")
    return _thread.d

def load_unique_targets(path):
    """signatures.jsonl -> {sig: [rows...]} (dedup levier 2)."""
    by_sig = collections.defaultdict(list)
    with open(path) as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if row.get("signature") and row.get("slot") is not None:
                    by_sig[row["signature"]].append(row)
    return by_sig

def fetch_one(pool: RpcPool, sig: str, slot: int, timeout: float):
    """getTransaction -> decode. Retourne (sig, events, nbytes) ou fallback."""
    try:
        data, nbytes = pool.call(
            "getTransaction",
            [sig, {"encoding": "json",
                   "maxSupportedTransactionVersion": 0,
                   "commitment": "finalized"}],
            timeout=timeout,
        )
    except Exception as exc:                      # 429/5xx/EOF déjà gérés par le pool
        return {"sig": sig, "slot": slot, "error": f"rpc:{exc}", "events": [], "bytes": 0}

    if not data.get("result"):
        return {"sig": sig, "slot": slot, "fallback": True, "events": [], "bytes": nbytes}

    try:
        report = decoder().decode_transaction_detailed(data, include_failed=True)
    except Exception as exc:
        return {"sig": sig, "slot": slot, "error": f"decode:{exc}", "events": [], "bytes": nbytes}

    return {"sig": sig, "slot": slot, "events": report.events, "bytes": nbytes}

def run(signatures_path, rpc_pool_path, workers=32, timeout=60):
    by_sig = load_unique_targets(signatures_path)
    pool = RpcPool.from_file(rpc_pool_path, timeout=timeout)
    out, fallbacks, errors = [], [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, pool, sig, rows[0]["slot"], timeout): sig
                for sig, rows in by_sig.items()}
        for fut in as_completed(futs):
            r = fut.result()
            if r.get("fallback"):
                fallbacks.append(r)
            elif r.get("error"):
                errors.append(r)
            else:
                out.append(r)
    # redistribuer chaque event vers tous les pools qui référencent cette sig
    events = []
    for r in out:
        for row in by_sig[r["sig"]]:
            for ev in r["events"]:
                events.append({"slot": row["slot"], "signature": r["sig"],
                               "block_time": row.get("block_time"),
                               "pool": row.get("pool"), "event": ev})
    return events, fallbacks, errors
```

Notes d'intégration :
- `RpcPool.call` renvoie `(data, nbytes)` et gère 429/5xx/failover.
- Les `fallback` doivent être regroupés **par slot** et traités par un
  `getBlock` unique par slot (pas un `getBlock` par signature).
- Garder l'écriture `events.jsonl` + la progression `(pool, jour)` existantes.

---

## 6. Plan d'exécution

### Phase 0 — Vérifications (30 min)

```bash
cd /home/legrandmonarqque/meteora-lp-transformer
PY=/home/legrandmonarqque/mg2/bin/python

# équivalence déjà prouvée ; re-tester sur l'endpoint retenu
$PY /tmp/opencode/equiv_test.py "$RPC"

# historique de chaque endpoint (result non nul obligatoire)
# -> cf. commande curl dans reports/PUBLIC_SOLANA_RPC.md §7
```

### Phase 1 — Pilote 1 jour LIBRA en `getTransaction` (1–2 h)

- 1 jour (ex. 2025-02-16, 33 040 sigs), dédoublonné.
- Mesurer : tx/s, 429/endpoint, taux de `result:null`, events, octets.
- **Valider que les events sont identiques** au run `getBlock` déjà fait pour
  ce jour (le jour 2025-02-16 est `complete` en base).
- Sortie dans `/tmp/opencode/`, **pas** dans `/data/meteora/final/`.

### Phase 2 — Pilote multi-IP (2–4 h)

- 3–5 IP × pool d'endpoints, sur 1 jour.
- Mesurer la capacité agrégée réelle et le taux de 429.
- Ajuster workers/pacing. Objectif : ≥ 60 tx/s agrégés.

### Phase 3 — LIBRA 46 jours

- Reprise idempotente, jour par jour.
- Cible : 8–13 h à 60–100 tx/s (~34 Go).
- Vérifier `signatures_done == signatures_total` pour chaque jour.

### Phase 4 — 4 000 pools (fenêtre nov. 2024 → mars 2025)

- Dédoublonnage global **tous pools confondus** (le plus gros gain).
- 40–67 M tx, 0,5–0,8 To, **6–12 jours** à 60–120 tx/s.
- Parquet final dans `/data/meteora/final`.

---

## 7. Critères de succès

| Critère | Seuil |
|---|---|
| Exactitude vs `getBlock` (échantillon) | 100 % d'events identiques |
| Signatures manquantes par jour | **0** |
| Doublons d'events | **0** |
| Taux de `result:null` résiduels | 0 après fallback `getBlock` |
| Débit agrégé pilote | ≥ 60 tx/s |
| Bande passante | ≤ 15 Ko/tx en moyenne |
| Reprise | relancer un jour = 0 doublon |
| Production | non touchée avant Phase 3 validée |

---

## 8. Anti-patterns (leçons mesurées)

- ❌ **24+ threads sur une seule IP** → 398 × 429, 0,48 tx/s.
- ❌ **Batch JSON-RPC sur le gratuit** → compte par appel, pas par requête ;
  tatum réserve le batch aux plans payants.
- ❌ **`api.mainnet` + `api.mainnet-beta`** → même quota, aucun gain.
- ❌ **publicnode pour l'historique** → `result:null` sur 2025.
- ❌ **Dimensionner avec `feb_swaps_month_est`** → gonflé ~23×.
- ❌ **`getBlock` pour le dataset complet** → ~120 To.
- ❌ **Réessayer en boucle un `result:null`** → brûle le quota pour rien ;
  basculer en `getBlock`.

---

## 9. Budget et temps attendus

| Run | tx | `getTransaction` | `getBlock` (référence) | Durée @ 60–120 tx/s |
|---|---:|---:|---:|---:|
| LIBRA 46 j | ~2,8 M | **~34 Go** | 6,3 To | 8–13 h |
| 4 000 pools | 40–67 M | **0,5–0,8 To** | 90–150 To | 6–12 j |

Coût dominant : le nombre d'IP/endpoints archive et, éventuellement, les
endpoints payants. La bande passante n'est plus un obstacle.

---

## 10. Livrable attendu de l'agent

1. `scripts/fetch_tx_pilot.py` (ou extension de `fetch_blocks_pilot.py`) avec
   `--mode gettransaction`, dédoublonnage, fallback `getBlock`, pacing pool.
2. Un rapport de pilote : tx/s, 429, bytes/tx, exactitude vs `getBlock`.
3. La mise à jour de `progress.py` si nécessaire (compteur `unique_signatures`).
4. **Aucune** modification de la prod avant validation du pilote 1 jour.
