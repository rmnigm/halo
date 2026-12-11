#!/usr/bin/env bash
set -euo pipefail

VARIANT="v1"
NPROC="2"
DATA_DIR=""
OUTPUT_ROOT="checkpoints/ft-gemma"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      VARIANT="$2"
      shift 2
      ;;
    --nproc)
      NPROC="$2"
      shift 2
      ;;
    --data-dir)
      DATA_DIR="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    *)
      echo "Usage: bash competition/ft_gemma/train.sh [--variant v1|v2] [--nproc 2] [--data-dir PATH] [--output-root PATH]" >&2
      exit 2
      ;;
  esac
done

case "$VARIANT" in
  v1)
    CFG_A="competition/ft_gemma/configs/stage5a_fullft.yaml"
    CFG_B="competition/ft_gemma/configs/stage5b_polish.yaml"
    ;;
  v2)
    CFG_A="competition/ft_gemma/configs/stage5a_v2_fullft.yaml"
    CFG_B="competition/ft_gemma/configs/stage5b_v2_polish.yaml"
    ;;
  *)
    echo "Unsupported --variant '$VARIANT' (expected v1 or v2)." >&2
    exit 2
    ;;
esac

export HALO_GEMMA4_FUSED_ROUTER=1
export HALO_FLEX_SLIDING=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export CUDA_DEVICE_MAX_CONNECTIONS=1

OUT_A="${OUTPUT_ROOT}/stage5a_${VARIANT}"
OUT_B="${OUTPUT_ROOT}/stage5b_${VARIANT}"

EXTRA_A=("--output_dir=${OUT_A}" "--report_to=none")
EXTRA_B=("--output_dir=${OUT_B}" "--report_to=none")

if [[ -n "$DATA_DIR" ]]; then
  EXTRA_A+=("--dataset=${DATA_DIR}/stage5a_${VARIANT}.parquet")
  EXTRA_B+=("--dataset=${DATA_DIR}/stage5b_${VARIANT}.parquet")
fi

echo "[ft-gemma] Stage 5A Pure Full-FT (${VARIANT}) -> ${OUT_A}"
torchrun --nproc_per_node="${NPROC}" scripts/training/decision.py "${CFG_A}" "${EXTRA_A[@]}"

STAGE5A_CKPT="$(find "${OUT_A}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
if [[ -z "${STAGE5A_CKPT}" ]]; then
  STAGE5A_CKPT="${OUT_A}"
fi

echo "[ft-gemma] Stage 5B Pure Full-FT Elite Polish (${VARIANT}) from ${STAGE5A_CKPT} -> ${OUT_B}"
torchrun --nproc_per_node="${NPROC}" scripts/training/decision.py \
  "${CFG_B}" \
  "--model_name_or_path=${STAGE5A_CKPT}" \
  "${EXTRA_B[@]}"

STAGE5B_CKPT="$(find "${OUT_B}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
if [[ -z "${STAGE5B_CKPT}" ]]; then
  STAGE5B_CKPT="${OUT_B}"
fi

echo "[ft-gemma] Pure Full-FT SFT complete -> ${STAGE5B_CKPT}"
