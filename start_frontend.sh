#!/usr/bin/env bash
# Start the cadrille frontend dev server. Backend must be running first.
set -euo pipefail
cd "$(dirname "$0")/frontend"

if [ ! -d "node_modules" ]; then
  echo "Installing npm dependencies..."
  npm install
fi

exec npm run dev
