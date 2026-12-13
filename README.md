# Verishield AI — Sports Image Classification

Fine-tuned ViT-Base (`google/vit-base-patch16-224`, 100 sports classes) Flask + Gunicorn service for `sports.verishield.ai`, containerized for **Google Cloud Run (NVIDIA L4 GPU)**.

## Endpoints
- `GET /` — Web upload UI (`static/index.html`)
- `POST /classify` — Multipart form upload (`image` field) returning top-1 and top-5 predictions
- `GET /health` — Health check (`200` when model is loaded, `503` otherwise)

## Local Run
```bash
conda activate pointtracker
python app.py
# Open http://127.0.0.1:8080
```

## Deploy to Google Cloud Run (NVIDIA L4 GPU) from GitHub

### Option A: Cloud Run Continuous Deployment (Cloud Build — no GitHub secrets needed)
1. In **Google Cloud Console → Cloud Run → Create Service** (or **Edit & Deploy New Revision**):
   - Choose **Continuously deploy from a repository** → **Set up with Cloud Build**
   - Connect GitHub repository `archie10/Verishield_ai` (branch `^main$`)
   - Build type: **Cloud Build configuration file** (`/cloudbuild.yaml`)
2. Ensure Artifact Registry repo `verishield` exists in `us-central1` (one-time):
   ```bash
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
   gcloud artifacts repositories create verishield \
     --repository-format=docker \
     --location=us-central1
   ```
3. Grant the Cloud Build service account `roles/run.admin`, `roles/iam.serviceAccountUser`, and `roles/artifactregistry.writer`.

### Option B: GitHub Actions (`.github/workflows/deploy-cloud-run.yml`)
In GitHub (`archie10/Verishield_ai` → **Settings → Secrets and variables → Actions**):
1. Add **Variable** `GCP_PROJECT_ID` = your Google Cloud project ID.
2. Add **Secret** `GCP_SA_KEY` = JSON key for a GCP service account with `Cloud Run Admin`, `Artifact Registry Writer`, and `Service Account User` roles.
3. Push to `main` (or trigger **Deploy to Google Cloud Run (NVIDIA L4 GPU)** manually under the **Actions** tab).

## Map Subdomain `sports.verishield.ai`

### Option 1: Cloud Run Native Domain Mapping (free, supported in `us-central1`)
1. Verify ownership of `verishield.ai` in Google Cloud (if not already verified):
   ```bash
   gcloud domains verify verishield.ai
   ```
2. Map `sports.verishield.ai` to the `verishield-sports` Cloud Run service:
   ```bash
   gcloud beta run domain-mappings create \
     --service=verishield-sports \
     --domain=sports.verishield.ai \
     --region=us-central1
   ```
3. Add the DNS record returned by that command at your DNS provider for `verishield.ai` (typically):
   - **Type**: `CNAME`
   - **Name / Host**: `sports`
   - **Value / Target**: `ghs.googlehosted.com.`
4. Google automatically provisions a managed TLS certificate for `https://sports.verishield.ai` (usually takes 5–15 minutes after DNS propagation).

### Option 2: Google Cloud External Application Load Balancer (multi-service / Cloud Armor WAF)
Create a Global External Application Load Balancer with a **Serverless NEG** pointing to `verishield-sports` in `us-central1`, attach a Google-managed SSL certificate for `sports.verishield.ai`, and point an `A` record for `sports` to the load balancer's static IP.
