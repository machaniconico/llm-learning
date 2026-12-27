#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$SCRIPT_DIR"
PORT=4321
STUDIO_PORT=8765
WITH_STUDIO=0
OPEN_BROWSER=1
DEV_PID=""
STUDIO_PID=""
BROWSER_WATCHER_PID=""

usage() {
  cat <<'EOF'
使い方: ./start-llm-learning.sh [オプション]

LLM Learning（Astro 学習サイト）を起動します。

オプション:
  --with-studio, --studio  Small LLM Studio も起動する
  --port <PORT>            学習サイトのポート (既定: 4321)
  --studio-port <PORT>     Small LLM Studio のポート (既定: 8765)
  --no-browser             ブラウザーを自動で開かない
  -h, --help               このヘルプを表示して終了する
EOF
}

validate_port() {
  local name="$1"
  local value="$2"
  if ! [[ "$value" =~ ^[0-9]+$ ]] || (( ${#value} > 5 )) || (( 10#$value < 1 || 10#$value > 65535 )); then
    echo "エラー: ${name} は 1〜65535 の整数で指定してください: ${value}" >&2
    exit 2
  fi
}

while (( $# > 0 )); do
  case "$1" in
    --with-studio|--studio)
      WITH_STUDIO=1
      shift
      ;;
    --port)
      if (( $# < 2 )); then
        echo "エラー: --port にはポート番号が必要です" >&2
        exit 2
      fi
      validate_port "--port" "$2"
      PORT=$((10#$2))
      shift 2
      ;;
    --studio-port)
      if (( $# < 2 )); then
        echo "エラー: --studio-port にはポート番号が必要です" >&2
        exit 2
      fi
      validate_port "--studio-port" "$2"
      STUDIO_PORT=$((10#$2))
      shift 2
      ;;
    --no-browser)
      OPEN_BROWSER=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      if (( $# > 0 )); then
        echo "エラー: 不明な引数です: $1" >&2
        exit 2
      fi
      ;;
    -*)
      echo "エラー: 不明なオプションです: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      echo "エラー: 不明な引数です: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

URL="http://localhost:${PORT}/llm-learning/"
STUDIO_URL="http://127.0.0.1:${STUDIO_PORT}/"

export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
NVM_NODE_DIR="$HOME/.nvm/versions/node"
if [[ -d "$NVM_NODE_DIR" ]]; then
  latest_node=$(ls -1 "$NVM_NODE_DIR" | sort -V | tail -n 1)
  if [[ -n "$latest_node" ]]; then
    export PATH="$NVM_NODE_DIR/$latest_node/bin:$PATH"
  fi
fi

cd "$APP_DIR"

open_browser() {
  [[ "$OPEN_BROWSER" == 1 ]] || return 0
  if command -v cmd.exe >/dev/null 2>&1; then
    cmd.exe /c start "" "$URL" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 || true
  fi
}

studio_responding() {
  curl -sS -o /dev/null --max-time 2 "$STUDIO_URL" 2>/dev/null
}

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  if [[ -n "$DEV_PID" ]] && kill -0 "$DEV_PID" 2>/dev/null; then
    kill "$DEV_PID" 2>/dev/null || true
    wait "$DEV_PID" 2>/dev/null || true
  fi
  if [[ -n "$BROWSER_WATCHER_PID" ]] && kill -0 "$BROWSER_WATCHER_PID" 2>/dev/null; then
    kill "$BROWSER_WATCHER_PID" 2>/dev/null || true
    wait "$BROWSER_WATCHER_PID" 2>/dev/null || true
  fi
  if [[ -n "$STUDIO_PID" ]] && kill -0 "$STUDIO_PID" 2>/dev/null; then
    kill "$STUDIO_PID" 2>/dev/null || true
    wait "$STUDIO_PID" 2>/dev/null || true
  fi
  exit "$exit_code"
}
trap cleanup EXIT INT TERM

if curl -fsS -o /dev/null "$URL" 2>/dev/null; then
  echo "LLM Learning は既に起動しています ($URL)"
  if [[ "$WITH_STUDIO" == 1 ]]; then
    if studio_responding; then
      echo "Small LLM Studio は既に起動しています ($STUDIO_URL)"
    else
      if [[ ! -d "$APP_DIR/studio" ]]; then
        echo "エラー: studio ディレクトリが見つかりません: $APP_DIR/studio" >&2
        exit 1
      fi
      echo "Small LLM Studio を起動しています ($STUDIO_URL)"
      (
        cd "$APP_DIR/studio"
        exec uv run --extra hf llm studio --port "$STUDIO_PORT"
      ) &
      STUDIO_PID=$!
    fi
  fi
  open_browser
  if [[ -n "$STUDIO_PID" ]]; then
    wait "$STUDIO_PID"
  fi
  exit 0
fi

if [[ "$WITH_STUDIO" == 1 ]]; then
  if studio_responding; then
    echo "Small LLM Studio は既に起動しています ($STUDIO_URL)"
  else
    if [[ ! -d "$APP_DIR/studio" ]]; then
      echo "エラー: studio ディレクトリが見つかりません: $APP_DIR/studio" >&2
      exit 1
    fi
    (
      cd "$APP_DIR/studio"
      exec uv run --extra hf llm studio --port "$STUDIO_PORT"
    ) &
    STUDIO_PID=$!
  fi
fi

echo "========================================="
echo "  LLM Learning を起動しています..."
echo "  URL: $URL"
if [[ "$WITH_STUDIO" == 1 ]]; then
  echo "  Studio URL: $STUDIO_URL"
fi
echo "  終了するにはこのウィンドウを閉じるか Ctrl+C"
echo "========================================="

if [[ "$OPEN_BROWSER" == 1 ]]; then
  (
    for ((attempt = 0; attempt < 120; attempt++)); do
      if curl -fsS -o /dev/null "$URL" 2>/dev/null; then
        open_browser
        break
      fi
      sleep 0.5
    done
  ) &
  BROWSER_WATCHER_PID=$!
fi

pnpm run dev --port "$PORT" --host 127.0.0.1 &
DEV_PID=$!
wait "$DEV_PID"
