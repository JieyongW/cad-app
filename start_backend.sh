#!/usr/bin/env bash
set -euo pipefail

# LLM API config
export LLM_API_BASE="https://api.deepseek.com/v1"
export LLM_API_KEY="sk-9ea845a042e64cd3a2d93d8e974d0237"
export LLM_MODEL="deepseek-chat"

if [ -n "${CONDA_PREFIX:-}" ] && [ -f "$CONDA_PREFIX/lib/libstdc++.so.6" ]; then
  export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
fi

cd "$(dirname "$0")/backend"

if [ -z "${CONDA_DEFAULT_ENV:-}" ] && [ -f "../.venv/bin/activate" ]; then
  source ../.venv/bin/activate
fi

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

WEIGHTS_DIR="$(pwd)/weights"
if [ -z "${CADRILLE_CKPT:-}" ]; then
  if [ -d "$WEIGHTS_DIR/cadrille-rl" ]; then
    CADRILLE_CKPT="$WEIGHTS_DIR/cadrille-rl"
  else
    CADRILLE_CKPT="maksimko123/cadrille-rl"
  fi
fi
if [ -z "${CADRILLE_PROCESSOR:-}" ]; then
  if [ -d "$WEIGHTS_DIR/qwen2-vl-processor" ]; then
    CADRILLE_PROCESSOR="$WEIGHTS_DIR/qwen2-vl-processor"
  else
    CADRILLE_PROCESSOR="Qwen/Qwen2-VL-2B-Instruct"
  fi
fi
: "${PORT:=8000}"

export CADRILLE_CKPT
export CADRILLE_PROCESSOR

echo "GPU:           cuda:$CUDA_VISIBLE_DEVICES"
echo "LD_PRELOAD:    ${LD_PRELOAD:-<unset>}"
echo "Checkpoint:    $CADRILLE_CKPT"
echo "Processor:     $CADRILLE_PROCESSOR"
echo "Listening on:  http://0.0.0.0:$PORT"
echo

exec uvicorn main:app --host 0.0.0.0 --port "$PORT" --workers 1
