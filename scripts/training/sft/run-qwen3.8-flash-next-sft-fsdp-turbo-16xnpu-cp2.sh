#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# CANN 9.2 environment regression: SFT, 16 NPUs, two steps.
# Run inside the validation container after starting its private Ray head.

set -ex
set -o pipefail
ulimit -n 65535
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source "$(command -v hyper_multicore_set_env.bash)"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export FSDPTURBO_DIR=/root/FSDPTurbo
export SGLANG_DIR=/root/sglang
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX="${RELAX:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
export MEGATRON=/root/Megatron-LM
export MEGATRON_BRIDGE_SRC=/root/Megatron-Bridge/src
export MINDSPEED=/root/MindSpeed
export PYTHONPATH="$RELAX:$FSDPTURBO_DIR:$SGLANG_DIR/python:$MEGATRON_BRIDGE_SRC:$MINDSPEED:$MEGATRON:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RAY_DEDUP_LOGS=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export TP_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-61700-61850}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61900-62050}"
export ASCEND_COREDUMP_SIGNAL=none
export ACLNN_CACHE_LIMIT=100000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export RELAX_SFT_ROPE_FP32=1
export RELAX_SFT_ROUTER_FP32=1
export RAY_TMPDIR=/tmp
export RAY_NO_WAIT=1
export NUM_ROLLOUT="${NUM_ROLLOUT:-2}"
export EXP_NAME="${EXP_NAME:-qwen3.8-flash-next-8layers-cp2-mtp-ple}"
export MODEL_DIR="${MODEL_DIR:-${HOME}/models}"
export SAVE_DIR="${SAVE_DIR-${RELAX}/checkpoints/${EXP_NAME}}"
export LOG_DIR="${LOG_DIR:-${RELAX}/log/${EXP_NAME}}"
export LOG_FILE="${LOG_FILE:-${LOG_DIR}/submit.log}"
export MASTER_ADDR=127.0.0.1
export RAY_OVERRIDE_JOB_RUNTIME_ENV=1
export RAY_ADDRESS="${RAY_ADDRESS:-127.0.0.1:39879}"
export RELAX_ENTRYPOINT_MODE=local

now=$(date "+%Y%m%d-%H%M%S")
SUBMISSION_ID="${SUBMISSION_ID:-${EXP_NAME}-${now}}"
RAY_API_SERVER_ADDRESS="${RAY_API_SERVER_ADDRESS:-http://${MASTER_ADDR}:39865}"
SEQ_LENGTH="${SEQ_LENGTH:-16384}"
PROJECT_NAME="${PROJECT_NAME:=Relax/sft/qwen3.8}"

HF_CHECKPOINT=${HF_CHECKPOINT:-${MODEL_DIR}/Qwen3.8-Flash-Next}
TRAIN_DATA="${TRAIN_DATA:?Set TRAIN_DATA to the training parquet file}"
TRAIN_FILES=(
    "'${TRAIN_DATA}'"
)
PROMPT_DATA="[$(IFS=,; echo "${TRAIN_FILES[*]}")]"

TURBO_CONFIG="${TURBO_CONFIG:-${RELAX}/scripts/training/sft/configs/qwen3_8_flash_next_8layers_cp2_sft.yaml}"

BACKEND_ARGS=(
   --train-backend fsdp_turbo
   --turbo-config "${TURBO_CONFIG}"
   --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-${SEQ_LENGTH}}"
)

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   ${SAVE_DIR:+--save "${SAVE_DIR}"}
   ${LOAD_PATH:+--load "${LOAD_PATH}"}
   ${SAVE_DIR:+--save-interval "${SAVE_INTERVAL:-1}"}
   --num-epoch 10
   --num-rollout "${NUM_ROLLOUT:-2}"
)

[ "${CALC_PER_TOKEN_LOSS:-1}" != "0" ] && PER_TOKEN_LOSS_FLAG=(--calculate-per-token-loss)
[ "${FREEZE_INDEXER_VISUAL:-1}" != "0" ] && FREEZE_PARITY_ARGS=(
   --freeze-params-name-list \
    "'(^|\.)self_attn\.indexer\.'" \
    "'(^|\.)visual\.'" \
    "'(^|\.)ple\.'"
)

SFT_ARGS=(
   --loss-type sft
   --prompt-data "${PROMPT_DATA}"
   --input-key messages
   --tool-key=
   --sft-training-mode cpt
   --sft-cpt-template multimodal
   --apply-chat-template
   --apply-chat-template-kwargs '{"add_generation_prompt":false}'
   --rollout-max-context-len "${SEQ_LENGTH}"
   --seq-length "${SEQ_LENGTH}"
   --multimodal-keys '{"image":"images"}'
   --global-batch-size "${GLOBAL_BATCH_SIZE:-16}"
   --micro-batch-size "${MICRO_BATCH_SIZE:-1}"
   --use-dynamic-batch-size
   --sft-oversize-strategy skip
   --calculate-per-token-loss
   --balance-data
   --per-rank-fetch
   --sft-prefetch-num-workers 16
   --sft-prefetch-buffer-size "${SFT_PREFETCH_BUFFER_SIZE:-512}"
   "${PER_TOKEN_LOSS_FLAG[@]}"
   "${FREEZE_PARITY_ARGS[@]}"
)

MISC_ARGS=(
   --colocate
   --use-health-check
)

mkdir -p "${LOG_DIR}" "$(dirname "${LOG_FILE}")"

export RUNTIME_ENV_JSON
RUNTIME_ENV_JSON=$(python3 - <<'ENVJSON'
import json
import os

keys = (
    "PYTHONPATH", "PYTHONUNBUFFERED", "CUDA_DEVICE_MAX_CONNECTIONS", "MASTER_ADDR",
    "RAY_DEDUP_LOGS", "HCCL_CONNECT_TIMEOUT", "HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME",
    "HCCL_HOST_SOCKET_PORT_RANGE", "HCCL_NPU_SOCKET_PORT_RANGE", "TP_SOCKET_IFNAME",
    "ASCEND_COREDUMP_SIGNAL", "PYTORCH_NPU_ALLOC_CONF", "ACLNN_CACHE_LIMIT",
    "RELAX_SFT_ROPE_FP32", "RELAX_SFT_ROUTER_FP32", "STREAMS_PER_DEVICE", "ASCEND_USE_FIA",
    "SGLANG_QSA_EXPAND_NATIVE_MIN_ROWS",
    "CPU_AFFINITY_CONF", "TASK_QUEUE_ENABLE",
)
env = {key: os.environ[key] for key in keys if key in os.environ}
env["RAY_OVERRIDE_JOB_RUNTIME_ENV"] = "1"
env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
print(json.dumps({"env_vars": env}))
ENVJSON
)
cd "$RELAX"
serve shutdown -y --address="${RAY_API_SERVER_ADDRESS}"

ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_API_SERVER_ADDRESS}" \
   --submission-id "${SUBMISSION_ID:-${EXP_NAME}-${now}}" \
   ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 -m relax.entrypoints.train \
   --resource '{"sft": [1, 0], "actor": [1, 16]}' \
   --sft-max-in-flight-steps "${SFT_MAX_IN_FLIGHT_STEPS:-4}" \
   --num-data-storage-units 8 \
   --nnodes 1 \
   --num-gpus-per-node 16 \
   "${BACKEND_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${SFT_ARGS[@]}" \
   "${MISC_ARGS[@]}"  2>&1 | tee "${LOG_FILE}"
