#!/usr/bin/env bash
# Standalone launcher — survives any parent shell.
# Usage:  ./run-demo.sh         # start both servers
#         ./run-demo.sh stop    # stop them

set -e
cd "$(dirname "$0")"
PID_DIR="/tmp/locallens-demo"
mkdir -p "$PID_DIR"

case "${1:-start}" in
  stop)
    for f in "$PID_DIR"/*.pid; do
      [ -f "$f" ] || continue
      kill "$(cat "$f")" 2>/dev/null && echo "stopped $(basename "$f" .pid)"
      rm -f "$f"
    done
    pkill -f "uvicorn app.api:app" 2>/dev/null || true
    pkill -f "vite.*5173"          2>/dev/null || true
    exit 0
    ;;
  start)
    pkill -f "uvicorn app.api:app" 2>/dev/null || true
    pkill -f "vite.*5173"          2>/dev/null || true
    sleep 1

    nohup uv run uvicorn app.api:app --host 127.0.0.1 --port 8000 \
      > "$PID_DIR/backend.log" 2>&1 &
    echo $! > "$PID_DIR/backend.pid"

    nohup bash -c "cd frontend && npm run dev -- --port 5173 --host 127.0.0.1" \
      > "$PID_DIR/frontend.log" 2>&1 &
    echo $! > "$PID_DIR/frontend.pid"

    echo "backend PID $(cat "$PID_DIR/backend.pid")  log: $PID_DIR/backend.log"
    echo "frontend PID $(cat "$PID_DIR/frontend.pid")  log: $PID_DIR/frontend.log"

    for i in 1 2 3 4 5 6 7 8 9 10; do
      B=$(curl -sf http://127.0.0.1:8000/health 2>/dev/null || echo "")
      V=$(curl -sf -o /dev/null -w "%{http_code}" http://127.0.0.1:5173/ 2>/dev/null || echo "")
      if [ -n "$B" ] && [ "$V" = "200" ]; then
        echo
        echo "READY"
        echo "  backend  http://127.0.0.1:8000/health  → $B"
        echo "  frontend http://127.0.0.1:5173/        → $V"
        echo
        echo "Open in browser:  http://127.0.0.1:5173/"
        echo "Stop:             ./run-demo.sh stop"
        exit 0
      fi
      sleep 1
    done
    echo "ERROR: servers did not become ready. Logs in $PID_DIR/" >&2
    exit 1
    ;;
  *)
    echo "usage: $0 [start|stop]" >&2
    exit 2
    ;;
esac
