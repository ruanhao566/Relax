#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TURBO_CONFIG="${TURBO_CONFIG:-${SCRIPT_DIR}/configs/qwen3_8_flash_next_8layers_all_optim_sft.yaml}"
export EXP_NAME="${EXP_NAME:-qwen3.8-flash-next-8layers-all-optim}"
export SEQ_LENGTH="${SEQ_LENGTH:-32768}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
export SFT_MAX_IN_FLIGHT_STEPS="${SFT_MAX_IN_FLIGHT_STEPS:-2}"
export SFT_PREFETCH_BUFFER_SIZE="${SFT_PREFETCH_BUFFER_SIZE:-2048}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-6}"
export SAVE_DIR="${SAVE_DIR-}"
exec bash "${SCRIPT_DIR}/run-qwen3.8-flash-next-sft-fsdp-turbo-16xnpu-cp2.sh"
