#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# CANN 9.2 environment regression: SFT, 16 NPUs, two steps.
# Run inside the validation container after starting its private Ray head.

set -ex
set -o pipefail
ulimit -n 65535
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export FSDPTURBO_DIR=/root/FSDPTurbo
export SGLANG_DIR=/root/sglang
export RELAX=/mnt/share/l30055792/fsdp_turbo/Relax1119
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
export HCCL_HOST_SOCKET_PORT_RANGE=63000-63150
export HCCL_NPU_SOCKET_PORT_RANGE=64000-64150
export ASCEND_COREDUMP_SIGNAL=none
export ACLNN_CACHE_LIMIT=100000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export RELAX_SFT_ROPE_FP32=1
export RELAX_SFT_ROUTER_FP32=1
export RAY_TMPDIR=/tmp
export RAY_NO_WAIT=1
export NUM_ROLLOUT=2
export EXP_NAME=cann92-env-20261120-sft-cp2-8layers-r5
export SUBMISSION_ID=cann92-env-20261120-sft-cp2-8layers-r5
export MODEL_DIR=/mnt/share/weight
export SAVE_DIR=/mnt/share/l30055792/RL/rl-run-state/cann92-env-20261120/sft/cp2-8layers/checkpoints
export LOG_DIR=/mnt/share/l30055792/RL/rl-run-state/cann92-env-20261120/sft
export LOG_FILE=/mnt/share/l30055792/RL/rl-run-state/cann92-env-20261120/sft/cp2-8layers-submit.log
export MASTER_ADDR=127.0.0.1
export RAY_OVERRIDE_JOB_RUNTIME_ENV=1
export RAY_ADDRESS=127.0.0.1:36389
export RELAX_ENTRYPOINT_MODE=local

now=$(date "+%Y%m%d-%H%M%S")
PROJECT_NAME="${PROJECT_NAME:=Relax/sft/qwen3.8}"

HF_CHECKPOINT=${HF_CHECKPOINT:-${MODEL_DIR}/Qwen3.8-Flash-Next}
TRAIN_FILES=(
    "'/mnt/share/s00791173/workspace/datasets/synth-exp63-seed42-le32k/synth-exp63-seed42-le32k.parquet'"
)
PROMPT_DATA="[$(IFS=,; echo "${TRAIN_FILES[*]}")]"

TURBO_CONFIG="${TURBO_CONFIG:-${RELAX}/configs/turbo_config/qwen3_8_flash_next_8layers_cp2_sft.yaml}"

BACKEND_ARGS=(
   --train-backend fsdp_turbo
   --turbo-config ${TURBO_CONFIG}
   --max-tokens-per-gpu 32768
)

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --save "${SAVE_DIR}"
   --save-interval 100000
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
   --rollout-max-context-len 32768
   --seq-length 32768
   --multimodal-keys '{"image":"images"}'
   --global-batch-size 16
   --use-dynamic-batch-size
   --sft-oversize-strategy skip
   --calculate-per-token-loss
   --balance-data
   --per-rank-fetch
   --sft-prefetch-num-workers 16
   --sft-prefetch-buffer-size 512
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
)
env = {key: os.environ[key] for key in keys if key in os.environ}
env["RAY_OVERRIDE_JOB_RUNTIME_ENV"] = "1"
env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
print(json.dumps({"env_vars": env}))
ENVJSON
)
cd "$RELAX"
serve shutdown -y --address="http://${MASTER_ADDR}:38275"

ray job submit ${RAY_NO_WAIT:+--no-wait} --address="http://${MASTER_ADDR}:38275" \
   --submission-id "${SUBMISSION_ID:-${EXP_NAME}-${now}}" \
   ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 -m relax.entrypoints.train \
   --resource '{"sft": [1, 0], "actor": [1, 16]}' \
   --sft-max-in-flight-steps 4 \
   --num-data-storage-units 8 \
   --nnodes 1 \
   --num-gpus-per-node 16 \
   "${BACKEND_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${SFT_ARGS[@]}" \
   "${MISC_ARGS[@]}"  2>&1 | tee "${LOG_FILE}"
