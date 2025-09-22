#!/usr/bin/env bash
# Run evaluate_model.py for a set of locally available models.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
OUTPUT_DIR=${OUTPUT_DIR:-$SCRIPT_DIR/results}
GGUF_DIR=${GGUF_DIR:-$SCRIPT_DIR/models}
OLLAMA_MODELS_DIR=${OLLAMA_MODELS_DIR:-$HOME/.ollama/models}
RUN_COUNT=${RUN_COUNT:-2}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-512}
TEMPERATURE=${TEMPERATURE:-0.2}
TOP_P=${TOP_P:-0.9}
PRETTY=${PRETTY:-0}
ENABLE_TRANSFORMERS=${ENABLE_TRANSFORMERS:-0}
OLLAMA_BASE_URL=${OLLAMA_BASE_URL:-}

# Update the model specs below to match the models you have available locally.
# Each item is a space separated list of key=value pairs. Supported keys:
#   name, engine, model_id, model_file, device, dtype, n_ctx, n_gpu_layers,
#   temperature, top_p, max_new_tokens, repeat
# The "name" key becomes a tag in the output filename.
MODELS=(
  # Add/adjust entries to match the checkpoints you have downloaded locally.
  # Each quantised file listed below corresponds to the mradermacher/gpt-oss-20b-GGUF repo.
  "name=gpt-oss-20b-q2_k engine=ollama model_id=hf.co/mradermacher/gpt-oss-20b-GGUF:Q2_K"
  "name=gpt-oss-20b-q3_k_s engine=ollama model_id=hf.co/mradermacher/gpt-oss-20b-GGUF:Q3_K_S"
  "name=gpt-oss-20b-q3_k_m engine=ollama model_id=hf.co/mradermacher/gpt-oss-20b-GGUF:Q3_K_M"
  "name=gpt-oss-20b-q3_k_l engine=ollama model_id=hf.co/mradermacher/gpt-oss-20b-GGUF:Q3_K_L"
  "name=gpt-oss-20b-iq4_xs engine=ollama model_id=hf.co/mradermacher/gpt-oss-20b-GGUF:IQ4_XS"
  "name=gpt-oss-20b-q4_k_s engine=ollama model_id=hf.co/mradermacher/gpt-oss-20b-GGUF:Q4_K_S"
  "name=gpt-oss-20b-q4_k_m engine=ollama model_id=hf.co/mradermacher/gpt-oss-20b-GGUF:Q4_K_M"
  "name=gpt-oss-20b-q5_k_s engine=ollama model_id=hf.co/mradermacher/gpt-oss-20b-GGUF:Q5_K_S"
  "name=gpt-oss-20b-q5_k_m engine=ollama model_id=hf.co/mradermacher/gpt-oss-20b-GGUF:Q5_K_M"
  "name=gpt-oss-20b-q6_k engine=ollama model_id=hf.co/mradermacher/gpt-oss-20b-GGUF:Q6_K"
  "name=gpt-oss-20b-q8_0 engine=ollama model_id=hf.co/mradermacher/gpt-oss-20b-GGUF:Q8_0"
)

mkdir -p "$OUTPUT_DIR"

for MODEL_SPEC in "${MODELS[@]}"; do
  read -r -a TOKENS <<<"$MODEL_SPEC"
  ARGS=()
  TAG=""
  ENGINE=""
  MODEL_FILE=""
  MODEL_FILE_ARG_INDEX=-1
  HAS_REPEAT=false
  HAS_MAX_NEW_TOKENS=false
  HAS_TEMPERATURE=false
  HAS_TOP_P=false

  for TOKEN in "${TOKENS[@]}"; do
    KEY=${TOKEN%%=*}
    VALUE=${TOKEN#*=}
    case "$KEY" in
      name) TAG="$VALUE" ;;
      engine)
        ENGINE="$VALUE"
        ARGS+=(--engine "$VALUE")
        ;;
      model_id) ARGS+=(--model-id "$VALUE") ;;
      model_file)
        ARGS+=(--model-file "$VALUE")
        MODEL_FILE="$VALUE"
        MODEL_FILE_ARG_INDEX=$((${#ARGS[@]} - 1))
        ;;
      device) ARGS+=(--device "$VALUE") ;;
      dtype) ARGS+=(--dtype "$VALUE") ;;
      n_ctx) ARGS+=(--n-ctx "$VALUE") ;;
      n_gpu_layers) ARGS+=(--n-gpu-layers "$VALUE") ;;
      temperature) ARGS+=(--temperature "$VALUE"); HAS_TEMPERATURE=true ;;
      top_p) ARGS+=(--top-p "$VALUE"); HAS_TOP_P=true ;;
      max_new_tokens) ARGS+=(--max-new-tokens "$VALUE"); HAS_MAX_NEW_TOKENS=true ;;
      repeat) ARGS+=(--repeat "$VALUE"); HAS_REPEAT=true ;;
      *)
        echo "[run_models.sh] Unknown key '$KEY' in MODEL_SPEC '$MODEL_SPEC'" >&2
        exit 1
        ;;
    esac
  done

  if [[ "$ENABLE_TRANSFORMERS" != "1" ]]; then
    for token in "${ARGS[@]}"; do
      if [[ "$token" == "transformers" ]]; then
        echo "[run_models.sh] Skipping ${TAG:-${MODEL_SPEC}} (ENABLE_TRANSFORMERS=$ENABLE_TRANSFORMERS)"
        continue 2
      fi
    done
  fi

  if [[ "$ENGINE" != "ollama" && -n "$MODEL_FILE" && ! -f "$MODEL_FILE" ]]; then
    ALT_PATH=""
    if [[ -d "$GGUF_DIR" ]]; then
      ALT_PATH=$(find "$GGUF_DIR" -maxdepth 1 -name "$(basename "$MODEL_FILE")" -print -quit 2>/dev/null || true)
    fi
    if [[ -z "$ALT_PATH" && -d "$OLLAMA_MODELS_DIR" ]]; then
      ALT_PATH=$(find "$OLLAMA_MODELS_DIR" -name "$(basename "$MODEL_FILE")" -print -quit 2>/dev/null || true)
    fi
    if [[ -n "$ALT_PATH" ]]; then
      echo "[run_models.sh] Resolved $(basename "$MODEL_FILE") at $ALT_PATH"
      MODEL_FILE="$ALT_PATH"
      if (( MODEL_FILE_ARG_INDEX >= 0 )); then
        ARGS[$MODEL_FILE_ARG_INDEX]="$ALT_PATH"
      fi
    fi
  fi

  if [[ "$ENGINE" != "ollama" && -n "$MODEL_FILE" && ! -f "$MODEL_FILE" ]]; then
    echo "[run_models.sh] Skipping $TAG (missing model file: $MODEL_FILE)" >&2
    continue
  fi

  if [[ "$HAS_REPEAT" == false ]]; then
    ARGS+=(--repeat "$RUN_COUNT")
  fi
  if [[ "$HAS_MAX_NEW_TOKENS" == false ]]; then
    ARGS+=(--max-new-tokens "$MAX_NEW_TOKENS")
  fi
  if [[ "$HAS_TEMPERATURE" == false ]]; then
    ARGS+=(--temperature "$TEMPERATURE")
  fi
  if [[ "$HAS_TOP_P" == false ]]; then
    ARGS+=(--top-p "$TOP_P")
  fi

  ARGS+=(--output-dir "$OUTPUT_DIR")
  if [[ -n "$TAG" ]]; then
    ARGS+=(--tag "$TAG")
  fi
  if [[ -n "$OLLAMA_BASE_URL" ]]; then
    ARGS+=(--ollama-base-url "$OLLAMA_BASE_URL")
  fi
  if [[ "$PRETTY" == 1 ]]; then
    ARGS+=(--pretty)
  fi

  echo "[run_models.sh] Evaluating ${TAG:-${MODEL_SPEC}}"
  "$PYTHON_BIN" "$SCRIPT_DIR/evaluate_model.py" "${ARGS[@]}"
  echo

done
