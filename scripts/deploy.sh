#!/usr/bin/env bash
# Auto-deploy script for the home server.
# Checks GitHub for new commits; if found, pulls and rebuilds Docker Compose cleanly.
#
# Manual run:
#   ./scripts/deploy.sh
#
# Automatic check every 2 minutes via cron (zero open router ports needed!):
#   crontab -e
#   */2 * * * * /path/to/repo/scripts/deploy.sh --if-changed >> /tmp/agent-engine-deploy.log 2>&1

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRANCH="${DEPLOY_BRANCH:-master}"
IF_CHANGED="${1:-}"

cd "$REPO_DIR"

git fetch origin "$BRANCH" --quiet

LOCAL_SHA="$(git rev-parse HEAD)"
REMOTE_SHA="$(git rev-parse "origin/$BRANCH")"

if [[ "$IF_CHANGED" == "--if-changed" && "$LOCAL_SHA" == "$REMOTE_SHA" ]]; then
  exit 0
fi

echo "[$(date -Is)] Deploying $BRANCH ($LOCAL_SHA -> $REMOTE_SHA)..."
git pull --ff-only origin "$BRANCH"

docker compose up -d --build --remove-orphans

# Clean dangling old images so the home server's disk never fills up
docker image prune -f >/dev/null 2>&1 || true

# Quick health verification
sleep 4
if curl -fsS http://127.0.0.1:${APP_PORT:-8000}/health >/dev/null 2>&1; then
  echo "[$(date -Is)] Deploy succeeded! Service is healthy."
else
  echo "[$(date -Is)] WARNING: Containers started, but /health did not respond yet. Check: docker compose logs -f app"
fi
