# Pipeline blockchain -> dataset Meteora

## Ressources PC constatees

| Element | Valeur |
|---|---|
| CPU | AMD Ryzen 7 5800X, 8 cœurs / 16 threads |
| RAM | 39 Go |
| GPU | AMD Radeon RX 7900 XT 20 Go, ROCm 7.2 |
| Disque systeme | NVMe 1,8 To, ~788 Go libres |
| Disque externe | Seagate 1,8 To, ~1,5 To libres |
| Reseau | Ethernet 2,5 GbE **non connecte** ; Wi-Fi 6E |
| OS | Ubuntu 24.04.5 |

Conclusion : le PC est bon pour **developper et entrainer**, pas pour ingerer
plusieurs centaines de To. Il manque le disque 4 To et un lien filaire.

## Projets existants

### Old Faithful / Yellowstone Faithful

- `rpcpool/yellowstone-faithful` (Go, AGPL-3.0, ~189 etoiles)
- `faithful-cli` : recupere les CAR files par epoch/CID, genere les index,
  lance un RPC serveur sur l'archive.
- Peut lire directement depuis Filecoin, ou depuis un CAR local.
- `--dag-scope=block` pour ne recuperer qu'un bloc/CID.
- C'est le programme d'installation le plus proche de "telecharger l'archive
  Solana et la parcourir".

### Carbon

- `sevenlabs-hq/carbon` (Rust, MIT, ~643 etoiles)
- Framework d'indexation Solana : datasources Geyser/RPC/historique,
  decodeurs types, processors.
- Contient deja `carbon-meteora-dlmm-decoder` pour le programme
  `LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo`.
- C'est le meilleur point de depart pour un indexeur Meteora maison.

### Autres

- `solana-labs/solana-bigtable` : warehouse/Bigtable, lourd.
- `solana-ledger-tool` : requetes historique par adresse via Bigtable.
- `pump-fun/carbon` : fork avec decodeur Meteora DLMM.
- Notre pipeline Python `meteora_lp/indexer/*` : decode/state/aggregate deja
  implemente et teste.

## Architecture recommandee

```text
Old Faithful CAR/Filecoin
        ↓
faithful-cli fetch / RPC local
        ↓
buffer NVMe 1–2 To
        ↓
Carbon ou notre decodeur Meteora
        ↓
state store (bins, positions)
        ↓
agregation 5 min
        ↓
Parquet final sur disque 4 To
        ↓
suppression du buffer/CAR
```

## GPU : utile ou pas ?

La RX 7900 XT peut aider pour :

- l'entrainement du transformer (ROCm/PyTorch deja operationnel) ;
- des calculs tensoriels/features en batch ;
- eventuellement du filtrage/agregation numerique.

Elle n'aide **pas** vraiment pour :

- le decodage Borsh variable-length des instructions ;
- le parsing des transactions ;
- la reconstruction des bins.

Raisons :

- pas de CUDA, pas de `cupy`/`cudf`/RAPIDS ;
- pas de nvCOMP (decompression GPU NVIDIA) ;
- le decodage est branchu et irregulier, peu adapte au GPU ;
- le vrai goulot est le CPU mono-thread + I/O + RAM.

Un GPU NVIDIA + RAPIDS/nvCOMP pourrait accelerer certaines etapes, mais le gain
reste limite. Le bon investissement est : **CPU 16–32 cœurs, 64–128 Go RAM,
NVMe, lien filaire**.

## Temps estime sur ce PC

- Telechargement 400 To a 2,5 Gbps : ~15 jours theoriques.
- Wi-Fi / reseau reel : plutot 1–3 mois.
- Scan/decode de centaines de milliards de transactions avec 8 cœurs :
  plusieurs mois, voire > 1 an.
- Le PC actuel ne peut pas ingerer tout l'historique Solana dans un temps
  raisonnable.

Pour un **sous-ensemble** (4 mois, 2 000 pools), c'est plus realiste :
- telecharger uniquement les epochs/CAR necessaires ;
- filtrer avec Carbon/Old Faithful ;
- traiter par lots ;
- supprimer les CAR apres extraction.

## Recommandation

1. Installer `faithful-cli` et tester `fetch` sur un epoch/CID.
2. Installer Carbon + `carbon-meteora-dlmm-decoder`.
3. Utiliser notre pipeline `meteora_lp/indexer` pour le state/aggregation.
4. Connecter le disque 4 To et l'Ethernet 2,5 GbE.
5. Commencer par un pilote LIBRA 1 pool / 1 jour.
6. Ne pas acheter de GPU pour le decodage : le CPU/RAM/disque sont prioritaires.
