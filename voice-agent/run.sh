#!/usr/bin/env bash
# Launch the whole voice agent: LiveKit dev server + agent worker + web UI.
# Stop everything with Ctrl-C.
set -euo pipefail
cd "$(dirname "$0")"

if ! grep -q "GROQ_API_KEY=." .env 2>/dev/null; then
  echo "⚠️  Set GROQ_API_KEY in .env first (free key: https://console.groq.com/keys)"
  exit 1
fi

PY=".venv/bin/python"
pids=()
cleanup() { echo; echo "Shutting down…"; for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

echo "▶ Starting LiveKit dev server…"
livekit-server --dev > /tmp/lk.log 2>&1 & pids+=($!)

echo "▶ Starting web UI (http://localhost:8080)…"
$PY token_server.py > /tmp/token.log 2>&1 & pids+=($!)

echo "▶ Starting agent worker (loading your voice — first start takes ~20s)…"
$PY agent.py dev 2>&1 | sed 's/^/[agent] /' & pids+=($!)

sleep 2
echo
echo "✅ Open  http://localhost:8080  in your browser and click “Start talking”."
echo "   Logs: /tmp/lk.log  /tmp/token.log"
echo "   Press Ctrl-C to stop everything."
wait
