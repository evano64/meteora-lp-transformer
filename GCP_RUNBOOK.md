# GCP Runbook — entrainement LP Transformer

Objectif : utiliser le credit etudiant Google Cloud (~300 $) pour les runs longs / plus gros modeles, sans laisser de VM allumee pour rien.

> Les prix sont indicatifs (2026). Verifie toujours la console GCP et les quotas de ton projet. Le credit de 300 $ est souvent un essai gratuit de 90 jours ; verifie qu'il est actif sur le compte `evan.lemore@epitech.eu` avant de lancer.

## 0. Securite

- Ne jamais coller le mot de passe ou une cle de compte dans le chat ou dans le repo.
- L'authentification se fait par `gcloud auth login` (navigateur) ou une cle de service dédiée, avec des droits limites.
- Ne pas laisser de VM GPU allumee apres le run : `stop` ou `delete`.
- Mettre une alerte budget a 50 / 150 / 250 $.

## 1. Installer gcloud (si absent)

```bash
curl https://sdk.cloud.google.com | bash
exec -l $SHELL
gcloud init
```

`gcloud` n'est pas installe sur la machine locale actuellement.

## 2. Verifier le compte, le projet et le credit

```bash
gcloud auth login
gcloud config list
gcloud projects list
gcloud billing accounts list
gcloud billing projects describe <PROJECT_ID>
```

Dans la console : **Billing > Credits** pour voir les 300 $. Si le credit n'est pas la, ne compte pas dessus.

Creer un projet dedie :

```bash
gcloud projects create meteora-lp --name="Meteora LP"
gcloud config set project meteora-lp
gcloud services enable compute.googleapis.com storage.googleapis.com
```

## 3. Alerte budget

Le plus simple est la console : **Billing > Budgets & alerts > Create budget** (300 $, alertes 50 % / 90 % / 100 %).

En CLI (la syntaxe depend de la version) :

```bash
gcloud billing budgets create \
  --billing-account=<BILLING_ACCOUNT_ID> \
  --display-name="meteora-lp-300" \
  --budget-amount=300USD \
  --threshold-rule=percent=0.5 \
  --threshold-rule=percent=0.9
```

## 4. Quota GPU

Les nouveaux projets ont souvent **0 GPU**. Dans la console : **IAM & Admin > Quotas**, chercher `NVIDIA L4 GPUs` dans `europe-west1` (ou `europe-west4`), demander 1. Cela peut prendre quelques heures a quelques jours. Sans quota, la creation de VM echouera.

Alternative : `T4` (plus lent, moins cher) ou `A100` (plus cher, inutile pour 7–20 M).

## 5. Creer la VM GPU (spot)

```bash
gcloud compute instances create lp-gpu \
  --zone=europe-west1-b \
  --machine-type=g2-standard-16 \
  --maintenance-policy=TERMINATE \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=200GB \
  --scopes=cloud-platform
```

- `g2-standard-16` : 1 L4, 16 vCPU, 64 Go. C'est adapte a notre env Python (14 workers).
- Spot : moins cher, peut etre interrompu ; le checkpoint toutes les 20 iterations permet de reprendre.
- `--instance-termination-action=STOP` : la VM s'arrete si elle est preemptee (mais le disque reste).
- Verifier : `gcloud compute instances list`.

## 6. Se connecter et preparer le code

```bash
gcloud compute ssh lp-gpu --zone=europe-west1-b -- -L 8000:127.0.0.1:8000
```

Sur la VM :

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
git clone <ton-repo> meteora-lp-transformer   # ou copier le tarball
cd meteora-lp-transformer
pip install numpy flask
```

Copier le dataset et les checkpoints depuis la machine locale (ou GCS) :

```bash
# depuis la machine locale
gcloud compute scp --recurse runs/general_dataset lp-gpu:~/meteora-lp-transformer/runs/
gcloud compute scp --recurse models lp-gpu:~/meteora-lp-transformer/
```

Pour le dataset v2 (50k tokens synthetiques), on ne copie que les priors (quelques Mo), pas les trajectoires.

## 7. Lancer l'entrainement

```bash
tmux new -s train
cd ~/meteora-lp-transformer
python scripts/train_general.py \
  --dataset runs/general_dataset \
  --iterations 6000 --n-envs 128 --n-workers 14 \
  --d-model 384 --n-layers 4 --n-heads 6 --ff-dim 1536 \
  --lr 2e-4 --ent-coef 0.003 \
  --out runs/lp_v7_gcp \
  --checkpoint-every 20 \
  --reward-clip 50 --per-token-limit 24 \
  --dashboard --dashboard-port 8000
```

Dashboard via le tunnel SSH : `http://localhost:8000`.

Detacher : `Ctrl-B` puis `D`. Reprendre : `tmux attach -t train`.

## 8. Sauvegarder les checkpoints sur GCS

```bash
gcloud storage buckets create gs://<bucket-meteora-lp> --location=europe-west1
while true; do
  gcloud storage cp runs/lp_v7_gcp/latest.pt gs://<bucket>/lp_v7_gcp/latest.pt
  sleep 600
done
```

Le checkpoint fait ~28 Mo ; le stockage est negligeable. En cas de preemption, recuperer le dernier checkpoint.

## 9. Arreter / supprimer

```bash
gcloud compute instances stop lp-gpu --zone=europe-west1-b
# une fois les resultats recuperes :
gcloud compute instances delete lp-gpu --zone=europe-west1-b
```

Une VM arretee ne coute plus le GPU/CPU, mais le disque (200 Go) reste facture quelques dollars par mois. Supprimer le disque si inutile.

## 10. Ordre de grandeur des couts

| Element | Estimation |
|---|---|
| L4 spot, 16 vCPU | ~0,25–0,60 $/h selon region/disponibilite |
| L4 on-demand | ~1,0–1,5 $/h |
| Run 7,2 M, 6000 iters (~15 h) | ~4–10 $ en spot |
| Run 20 M, 6000 iters | ~2–4x plus lent, ~10–30 $ |
| Dataset v2 (50k tokens, generation CPU) | ~5–20 $ selon duree |
| Stockage 200 Go | ~8 $/mois |
| Egress | quasi nul si tout reste dans la meme region |

Avec 300 $, tu as largement de quoi faire **plusieurs dizaines de runs 7,2 M** ou **quelques runs 20 M**. Le quota GPU est le vrai frein, pas le budget.

## 11. Ce qu'il faut faire avant de payer

1. Faire le **generateur de regimes** et un run 7,2 M en local (gratuit).
2. Verifier que la validation reelle s'ameliore.
3. Seulement ensuite, louer le L4 pour un 20 M/70 M ou plusieurs runs en parallele.
4. Ne pas louer une A100 pour un modele de 7 M : le CPU de simulation est souvent le goulot, pas le GPU.

## 12. Si le credit etudiant ne passe pas

- Verifier que le compte est bien `evan.lemore@epitech.eu` et que le projet est lie au bon compte de facturation.
- Le credit de 300 $ est un essai gratuit ; il peut etre expire ou limite aux services non-GPU.
- Alternative : le GPU local (AMD 7900 XT) fonctionne deja pour le 7,2 M ; GCP est surtout utile pour les runs longs/paralleles ou CUDA.
- Autres options : Colab Pro (GPU limite), Lambda Labs/RunPod (GPU a l'heure), ou une machine CUDA pretee.
