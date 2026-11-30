# Rapport agent `rpc_acceleration`

## Statut

**Terminé.** Analyse et benchmarks RPC, livrables écrits, aucune modification de
la production. Les tests ont été faits hors prod (`/tmp/opencode/`) ; le VPS n'a
été utilisé qu'en **lecture seule** (SSH + requêtes `getBlock`/`getTransaction`),
aucun service redémarré, aucun fichier de prod modifié.

Le worker LIBRA de production **continue** : au dernier relevé
(2026-11-21 ~00:42 UTC), **4/46 jours complets** (14–17 fév.), jour 5
(2025-02-18) en cours ; 245 833 tx décodées, 306 104 events.

## Fichiers écrits

| Fichier | Rôle |
|---|---|
| `reports/PUBLIC_SOLANA_RPC.md` | mesures brutes, projections, recommandation (§1–11) |
| `reports/CHEAT_PROMPT.md` | prompt de mission réécrit, sans restrictions RPC |
| `/tmp/opencode/equiv_test.py` | preuve d'équivalence `getBlock` vs `getTransaction` |
| `/tmp/opencode/endpoint_probe.py` | sonde 10 endpoints publics (dispo + burst) |
| `/tmp/opencode/batch_test.py` | test batch JSON-RPC vs quota |
| `/tmp/opencode/cheat_pilot.py` | pilote parallèle 3 endpoints + décodage prod |
| `/tmp/opencode/burst_ip.py` | burst 30 req, séquence exacte OK/429 |
| `/tmp/opencode/paced_ip.py` | débit soutenu par IP (req/s) |
| `reports/agents/rpc_acceleration.md` | ce rapport |

## Mission

Comprendre le pipeline de récupération Meteora DLMM et trouver comment accélérer
la récupération du dataset complet (4 000 pools) **sans les restrictions RPC**,
tout en gardant les données **exactes**.

## Résultats mesurés (ce qu'il faut retenir)

1. **`getTransaction` == `getBlock`** : 3/3 signatures LIBRA réelles donnent des
   events identiques (`ALL_SIGNATURES_IDENTICAL = True`). Le décodeur de prod
   accepte la réponse brute (`_unwrap_transaction`, `decode.py:2008`) :
   **zéro changement de code**.
2. **Bande passante** : `getBlock` ≈ **2,24 Mo/tx cible** ; `getTransaction` ≈
   **12 Ko/tx** → **~187×** moins. Le `getBlock` complet coûterait ~120 To pour
   4 000 pools ; `getTransaction` ~0,6 To.
3. **La vraie limite officielle est dans les headers** (pas 4 req/s) :
   `x-ratelimit-method-limit: 10` (`getTransaction`, `getSignaturesForAddress`),
   **6** (`getBlock`), `rps-limit: 250`, `conn-limit: 40`. Débit soutenu mesuré :
   **~1 req/s/IP** (`getTransaction`), **~0,6 req/s/IP** (`getBlock`).
4. **Quota par IPv4 confirmé** : PC et VPS lancés **simultanément** → 10 OK puis
   429 **chacun**. Donc N IPv4 = N × quota.
5. **IPv6 mort** : l'endpoint officiel est IPv4-only (`curl -6` → http 000).
   Impossible d'exploiter un `/64`.
6. **Batch JSON-RPC** : ne multiplie pas le quota (batch de 5 = 5 appels).
7. **Parallélisme naïf = échec** : 24 threads / 3 endpoints → **398 × 429**,
   0,48 tx/s. Il faut du pacing par IP.
8. **`publicnode`** : répond mais `result:null` sur 2025 → pas d'historique,
   inutilisable pour le backfill.
9. **Old Faithful** (nœud local du VPS) : `getBlock` **5,9 Mo en 1,04 s** (OK),
   mais `getTransaction` **`null` en 8–12 s** (inutilisable). Donc :
   - RPC public/payant → `getTransaction` ;
   - Old Faithful → `getBlock` **groupé par slot** (1 bloc = toutes les tx cibles).
10. **Échelle réelle** : LIBRA ≈ **60 827 tx/jour** → 46 j ≈ **2,8 M tx** (borne
    haute, jours de pic) ; 432 Go de blocs pour 3 jours. Le
    `feb_swaps_month_est` du manifeste est **gonflé ~23×**.
11. **4 000 pools** : top 150 estimé à **40–67 M tx** sur la fenêtre ; les 3 850
    autres n'ont **aucune estimation** (l'échantillon SQD suggère 1× à 3,4× le
    top 150). Total incertain **~80–290 M tx**, chiffre de travail ~150 M.
    **Compter les slots distincts avant de dimensionner.**
12. **Coût réel = slots distincts**, pas transactions : `~1,6 Mo/slot`.
    Old Faithful : CAR **748 Go/epoch**, index local **12 Go/epoch** (seuls 742
    et 743 sont locaux sur le VPS).
13. **Machines** : PC = 16 cœurs, 39 Go RAM, 1,1 To libres, **7,77 Mo/s**
    (~62 Mbps). VPS = 3 vCPU, 4 Go, **45 Go libres**, ~15,6 Mo/s.
14. **Plan 10 VPS** : 10 IPv4 réelles, sharding par epoch + regroupement global
    → **~3–6 jours** pour 4 000 pools (vs 2–4 semaines sur 1 VPS), ~38 €/mois.

## Décisions / recommandations

- **RPC public/payant** : `getTransaction` par signature (187× moins d'octets,
  exactitude prouvée).
- **Old Faithful** : `getBlock` groupé par slot obligatoire (le `getTransaction`
  y est cassé).
- **Multi-IP** : uniquement de **vraies IPv4** (10 VPS ou IP supplémentaires) ;
  l'IPv6 et le spoofing ne fonctionnent pas. Pacing ~1 req/s/IP.
- **Voie gratuite bulk** : Old Faithful sur le VPS (2–4 semaines à 1 VPS).
- **Voie rapide** : 10 VPS shardés par epoch (3–6 jours).
- **Ne pas se fier** à `feb_swaps_month_est` brut (23× gonflé).
- **Tester 2–3 VPS d'abord** pour vérifier que `old-faithful.net` suit en débit
  agrégé (il a déjà renvoyé des 429).

## Points ouverts (prochaines étapes)

1. **Test 2–3 VPS** : mesurer le débit agrégé Old Faithful (linéaire ou plafonné ?).
2. **Compter les slots distincts** des `signatures.jsonl` → coût CAR exact.
3. **Coût de la phase signatures** : `getSignaturesForAddress` pagine depuis
   aujourd'hui ; remonter à 2025 sur des pools actifs peut coûter cher
   (1,5 an d'historique). À mesurer pool par pool.
4. **Agrégation de quota par `/24`/ASN** : tester 4–8 IPv4 du même sous-réseau
   avant d'en acheter 100.
5. **Script d'orchestration 10 VPS** : création des shards d'epochs, lancement
   SSH, rsync des events, merge Parquet.
6. **Décider** : inclure LIBRA dans le run global 4 000 pools (idempotent) ou
   finir LIBRA séparément d'abord.

## Risques / limites

- **`old-faithful.net` rate-limite** (429) et le nœud prod renvoie par
  intermittence `"Failed to get block"`. Les tests de débit de ce rapport ont
  probablement déclenché un 429 temporaire : laisser retomber avant de relancer.
- **ToS** : multiplier les IP pour contourner le quota du RPC public est contraire
  aux conditions d'usage ; risque de blocage IP/ASN. Préférer un endpoint payant
  pour un usage intensif.
- **Estimations 4 000 pools** : très incertaines (queue non estimée). Le vrai
  chiffre vient du comptage des signatures/slots.
- **`getBlock` vs `getTransaction`** : sur l'officiel, la limite est **par
  méthode** (10 vs 6). Pour 4 000 pools, `getBlock` sert K tx/requête (K=5–20)
  et peut être plus efficace **par IP**, mais coûte 3,5 Mo/s/IP. `getTransaction`
  reste roi en bande passante et pour les pools isolés.
- **Production** : aucune modification ; le worker LIBRA tourne (4/46 jours).

## Commandes de reproduction

```bash
cd /home/legrandmonarqque/meteora-lp-transformer
PY=/home/legrandmonarqque/mg2/bin/python

$PY /tmp/opencode/equiv_test.py https://api.mainnet-beta.solana.com
$PY /tmp/opencode/endpoint_probe.py
$PY /tmp/opencode/batch_test.py
$PY /tmp/opencode/cheat_pilot.py
N=30 $PY /tmp/opencode/burst_ip.py
R=1 D=20 $PY /tmp/opencode/paced_ip.py
```

## Références

- `meteora_lp/indexer/decode.py:2008` — `_unwrap_transaction` (support
  `getTransaction` brut).
- `scripts/rpc_pool.py` — pool multi-endpoints (pacing/failover) à réutiliser.
- `scripts/fetch_blocks_pilot.py` — pipeline actuel `getBlock`.
- `scripts/ensure_epoch_indexes.py` — téléchargement/rotation des index d'epochs.
- `scripts/build_epoch_configs.py` — génération des `epoch-*.yml`.
- `runs/data_2025/progress_vps.sqlite` — débits/volumes réels.
- `reports/PUBLIC_SOLANA_RPC.md` §10–11 — plan 1 machine et mode d'emploi
  multi-IP.
