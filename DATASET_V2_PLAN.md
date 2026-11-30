# Dataset v2 — generateur de regimes calibre sur les 10 plus gros tokens

## Objectif

Produire un dataset **beaucoup plus gros** que les 149 tokens actuels, dont les regimes ressemblent aux 10 tokens Meteora les plus volumineux, **sans copier leurs trajectoires exactes**.

Le point cle : **plus de copies du meme token ne suffit pas**. Le stage 2 et le hard150 ont montre qu'a partir d'un moment, plus d'iterations sur les memes variantes synthetiques **degradent** les vraies fenetres. Il faut ajouter de la **diversite de regimes**, pas de la repetition.

## 1. Priors estimes sur les 10 tokens

Pour chaque token cible (GTA6, TTWO, mihao, SPCX, DacityCoin, cbBTC, STONK, HYPE, MET, ANTHROPIC) :

- rendements 5 min : block bootstrap, GARCH/regime-switching, jumps, drawdown/rebond, profil de lancement/ATH ;
- volume : queues epaisses, correlation volume-volatilite, pics, saisonnalite intraday ;
- frais : base + dynamique, part protocole, bin step, decimals ;
- liquidite : TVL, nombre de bins, profil de valeur par bin (snapshot on-chain), concentration ;
- comportement des autres LP : recentrage/retrait, distribution de largeur.

On stocke ces priors dans un JSON de quelques Mo, pas les 50 000 trajectoires.

## 2. Generateur

Pour chaque echantillon :

1. tirer une **famille de regime** avec un poids proportionnel au volume/TVL des 10 :
   - `gta6_like` : lancement high-fee, baisse progressive, volume eleve ;
   - `ttwo_like` : gros volume, baisse moderee ;
   - `mihao_like` : high-fee, baisse forte ;
   - `spcx_like` : frais faibles, range ;
   - `dacity_like` : crash extreme ;
   - `cbbtc_like` : faible volatilite, faibles frais ;
   - `stonk_like`, `hype_like`, `met_like`, `anthropic_like` : regimes intermediaires.
2. tirer les parametres dans les priors de la famille (avec du bruit lognormal) ;
3. generer une trajectoire 7–30 jours avec **3 regimes** (calme / tendance / crash) et des sauts ;
4. generer le volume, les frais, le bin step, les decimals, la TVL et un profil de liquidite par bin (melange/shift des profils reels) ;
5. simuler les autres LP (recentrage, retrait) et le flux retail/arb ;
6. utiliser le **moteur DLMM exact** et le masque chute.

Le generateur tourne **a la volee** dans `HardTokenEnv` : pas besoin de stocker 50 000 tokens. On stocke les priors et une seed.

## 3. Taille cible

| Element | Valeur |
|---|---|
| Familles | 10 |
| Variantes par famille | 5 000 |
| Tokens synthetiques | 50 000 |
| Duree | 7 jours (ou 7–30) |
| Bougies 5 min | ~100 M |
| Fenetres 1 jour | ~7,2 M |
| Episodes effectifs (x40) | ~290 M |
| Stockage des priors | quelques Mo |
| Stockage si on materialise tout | ~10–30 Go |

Le facteur limitant n'est plus le disque mais le **compute** et la **fidelite des priors**.

## 4. Piege a eviter : la fuite

Si on estime les priors sur les 10 tokens et qu'on evalue sur ces 10 tokens, le benchmark devient **in-distribution** : le modele a vu leurs statistiques. Ce n'est pas forcement interdit, mais ce n'est plus un test de generalisation.

Deux protocoles propres :

- **Leave-one-token-out** : generer des variantes de 9 tokens, evaluer sur le 10e, tourner.
- **Holdout top-20** : garder 20 tokens reels hors generation et les utiliser comme validation/test ; les 10 restent la cible finale.

## 5. Validation

- Benchmark fixe des 10 tokens reels, 3 seeds.
- Un jeu **top-20/top-50** de tokens reels non utilises pour les priors.
- Early stopping sur la validation reelle, pas sur le PnL synthetique.
- Comparer 7,2 M / 20 M / 70 M a dataset constant pour isoler l'effet taille.

## 6. Indexeur : le vrai gain de fidelite

Le generateur synthetique donne l'echelle ; il ne remplace pas l'historique de liquidite par bin. Pour les 10 tokens, un indexeur (Helius, Bitquery, Dune, Geyser) permettrait de rejouer les swaps et les ajouts/retraits, donc de connaitre la **vraie part de frais** a chaque instant.

Avec 300 $ de credit cloud, l'ordre de priorite est :

1. GPU spot pour les runs de training (le plus utile) ;
2. eventuellement un mois d'indexeur pour les 10 tokens (si le budget le permet) ;
3. stockage GCS pour les checkpoints/datasets.

## 7. Recommendation

- **Etape 1 (local, gratuit)** : coder le generateur de regimes et faire un run 7,2 M avec validation reelle. On saura si la diversite synthetique aide avant de payer du cloud.
- **Etape 2 (GCP)** : si l'etape 1 est positive, louer un L4 spot pour un run 20 M/70 M ou plusieurs runs en parallele.
- **Etape 3 (indexeur)** : seulement si on veut un chiffre exact en dollars ; sinon le modele champ moyen reste une estimation.

Fichier lie : `GCP_RUNBOOK.md`.
