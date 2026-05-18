#!/usr/bin/env bash
#
# vm-setup.sh — provision a single Compute Engine VM (Debian/Ubuntu) to run the
# cost-aware RAG stack via docker-compose: qdrant + typesense + redis + api.
# Observability is Langfuse Cloud (configured via .env), so nothing extra runs here.
#
# Idempotent: safe to re-run. Installs Docker only if missing, refreshes the
# repo, and (re)starts the stack.
#
# Usage (on the VM) — this repo is private, so pick one:
#   - copy the project to the VM (e.g. `gcloud compute scp` a tarball) and run
#     `./deploy/vm-setup.sh` from inside the checkout; or
#   - `gh auth login` on the VM, then `REPO_URL=<repo-url> ./deploy/vm-setup.sh`.
#
# Env vars:
#   REPO_URL   git URL to clone when no checkout is present. For a private repo
#              this must be an authenticated URL or git creds must be set up.
#   APP_DIR    install location (default: $HOME/rag-app)
set -euo pipefail

APP_DIR="${APP_DIR:-$HOME/rag-app}"
REPO_URL="${REPO_URL:-}"

log() { printf '\033[1;36m[vm-setup]\033[0m %s\n' "$*"; }

# --- 1. Docker + compose plugin ---------------------------------------------
if ! command -v docker >/dev/null 2>&1; then
  log "installing Docker Engine + compose plugin"
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER" || true
  log "Docker installed. You may need to log out/in for group membership."
else
  log "Docker already present: $(docker --version)"
fi

# --- 2. Repo ----------------------------------------------------------------
if [ -f "docker-compose.yml" ] && [ -d "src" ]; then
  log "running from an existing checkout: $(pwd)"
  APP_DIR="$(pwd)"
elif [ -d "$APP_DIR/.git" ]; then
  log "updating existing checkout at $APP_DIR"
  git -C "$APP_DIR" pull --ff-only
else
  if [ -z "$REPO_URL" ]; then
    echo "ERROR: REPO_URL not set and no checkout found. Set REPO_URL or run from the repo." >&2
    exit 1
  fi
  log "cloning $REPO_URL into $APP_DIR"
  git clone "$REPO_URL" "$APP_DIR"
fi
cd "$APP_DIR"

# --- 3. .env ----------------------------------------------------------------
if [ ! -f ".env" ]; then
  log "creating .env from .env.example — EDIT IT before the stack is useful"
  cp .env.example .env
  cat <<'EOF'

  >>> ACTION REQUIRED: edit .env on this VM and set:
  >>>   GROQ_API_KEY=<your key>
  >>>   API_KEY=<a real secret, not "changeme">
  >>>   EMBEDDING_BACKEND=google  + GOOGLE_API_KEY=<key>   (recommended on a
  >>>     2GB e2-small: avoids loading the ~2GB local BGE-M3 model)
  >>>   LANGFUSE_ENABLED=false    (Langfuse is not run on the prod VM)
  >>> Then re-run this script.

EOF
  exit 0
fi

# --- 4. Start the stack (no observability profile) --------------------------
log "building and starting qdrant + typesense + redis + api"
docker compose up -d --build

# --- 5. Ingest the corpus ---------------------------------------------------
shopt -s nullglob
pdfs=(data/raw/*.pdf)
if [ ${#pdfs[@]} -gt 0 ]; then
  log "ingesting ${#pdfs[@]} PDF(s) from data/raw/"
  docker compose run --rm api uv run python -m src.cli ingest
else
  log "no PDFs in data/raw/ — copy them to the VM and run:"
  log "  docker compose run --rm api uv run python -m src.cli ingest"
fi

log "done. health: curl http://localhost:8080/health"
log "remember to open TCP:8080 in the GCP firewall for external access."
