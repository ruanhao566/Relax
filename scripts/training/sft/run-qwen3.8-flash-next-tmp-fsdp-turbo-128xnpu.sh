#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Qwen3.8-Flash-Next (qwen4_exp) SFT smoke, 8xNPU single-node, ray-submit
# launch, FSDPTurbo training backend (mjy/FSDPTurbo source tree).
#
# Usage:
#   bash torchrun.sh
#
# Structure mirrors sft-fsdp-turbo.sh (Relax Ray orchestration). Differences:
#   - Model: Qwen3.8-Flash-Next — the fsdp_turbo actor detects qwen4_exp
#     configs and applies the full patch chain (QSA triton indexer, GDN/NPU
#     fused ops, MTP head, PLE n-gram CPU offload) before FSDPTurbo wrapping.
#   - fsdp_turbo package: the mjy/FSDPTurbo deployment (qwen3_8 support),
#     injected via PYTHONPATH ahead of any pip-installed fsdp_turbo —
#     override FSDPTURBO_DIR if it lives elsewhere on the cluster.
#   - Turbo plan: configs/turbo_config/qwen3_8_flash_next_8npu_smoke.yaml
#     (FSDP=8 + EP=8, 2-layer smoke, MTP on). For the full 64-NPU run, copy
#     the yaml and raise the parallel sizes / layer count.
#   - HF checkpoint and training data paths are placeholders — fill the TODOs
#     below before the first real run.
#
# Environment overrides:
#   FSDPTURBO_DIR   # mjy/FSDPTurbo deployment (default: shared mount path)
#   TURBO_CONFIG    # turbo yaml (default: qwen3_8_flash_next_8npu_smoke.yaml)
#   HF_CHECKPOINT   # Qwen3.8-Flash-Next HF checkpoint dir
#   TRAIN_FILE_1..N # training parquet/jsonl files (quoted, comma-joined)

set -ex
set -o pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
ulimit -n 65535


now=$(date "+%Y-%m-%d-%H-%M-%S")
echo 当前时间:

TURBO_CONFIG="qwen3_8_flash_next.yaml"
#echo "==============" 2>&1 | tee "$LOG_PATH"
#cat "$0" 2>&1 | tee -a "$LOG_PATH"
#echo "==============" 2>&1 | tee -a "$LOG_PATH"
#cat "$TURBO_CONFIG" 2>&1 | tee -a "$LOG_PATH"
#echo "==============" 2>&1 | tee -a "$LOG_PATH"


export HCCL_SOCKET_IFNAME=enp23s0f3
export GLOO_SOCKET_IFNAME=enp23s0f3
export TP_SOCKET_IFNAME=enp23s0f3
PYTHONPATH=/root/Relax/test:$PYTHONPATH
export PYTHONUNBUFFERED=1
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
export ASCEND_LAUNCH_BLOCKING=0
export ASCEND_COREDUMP_SIGNAL=none
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HCCL_HOST_SOCKET_PORT_RANGE=63000-63150
export HCCL_NPU_SOCKET_PORT_RANGE=64000-64150
#export RAY_DEDUP_LOGS=0
#export PYTHONBUFFERED=1
export HCCL_NPU_SOCKET_PORT_RANGE="22000,22999"
# export ASCEND_LAUNCH_BLOCKING=1
export ACLNN_CACHE_LIMIT=100000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_CONNECT_TIMEOUT=7200
export RAY_memory_usage_threshold=0.97
#export RELAX_SFT_ALIGN_DEBUG=1
export RELAX_SFT_ROPE_FP32=1
export RELAX_SFT_ROUTER_FP32=1
export DATA_DIR="${DATA_DIR:?Set DATA_DIR to the training parquet directory}"
unset TRAIN_PARQUET

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

# --- FSDPTurbo source: the mjy tree (qwen3_8 / qwen4_exp support) ---
# Exported BEFORE the entrypoint is sourced so local-npu.sh / ray-job-npu.sh
# embed it into the job's RUNTIME_ENV_JSON PYTHONPATH. PYTHONPATH precedes
# site-packages, so this shadows any pip-installed fsdp_turbo. The path must
# exist on every Ray node (shared mount).

# Auto-source local environment when not launched via an external entrypoint
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "scripts/entrypoint/local-npu-multinode.sh"
fi

PROJECT_NAME="${PROJECT_NAME:=Relax/sft/qwen3.8}"
EXP_NAME=qwen3.8-flash-next-sft-fsdp-turbo-npu64die-smoke
LOG_DIR=/root/Relax/logs
LOG_PATH="${LOG_DIR}/turbo-${now}-${RANK}.log"

echo "==============" 2>&1 | tee "$LOG_PATH"
cat "$0" 2>&1 | tee -a "$LOG_PATH"
echo "==============" 2>&1 | tee -a "$LOG_PATH"
cat "$TURBO_CONFIG" 2>&1 | tee -a "$LOG_PATH"
echo "==============" 2>&1 | tee -a "$LOG_PATH"

# data files (parquet/jsonl, OpenAI-messages or ShareGPT conversations).
#TRAIN_FILES=(
#)
#PROMPT_DATA="[$(IFS=,; echo "${TRAIN_FILES[*]}")]"


TRAIN_FILES=()
for f in "${DATA_DIR}"/*.parquet; do
    TRAIN_FILES+=("'${f}'")
done
PROMPT_DATA="[$(IFS=,; echo "${TRAIN_FILES[*]}")]"

# TURBO_CONFIG="${TURBO_CONFIG:-${SCRIPT_DIR}/configs/turbo_config/qwen3_8_flash_next_48layers_128dienpu_womtp.yaml}"
#TURBO_CONFIG="${TURBO_CONFIG:-${SCRIPT_DIR}/configs/turbo_config/qwen3_8_flash_next_48layers_128npu_16k_cp1_fp32.yaml}"

BACKEND_ARGS=(
   --train-backend fsdp_turbo
   --turbo-config ${TURBO_CONFIG}
   --max-tokens-per-gpu 32768
)

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the model directory}"
   --save "${SAVE_DIR:?Set SAVE_DIR to the checkpoint output directory}"
   --save-interval 5000
   # --num-rollout 1000
   --num-epoch 3
)

[ "${CALC_PER_TOKEN_LOSS:-1}" != "0" ] && PER_TOKEN_LOSS_FLAG=(--calculate-per-token-loss)

#[ "${FREEZE_INDEXER_VISUAL:-1}" != "0" ] && FREEZE_PARITY_ARGS=(
#   --freeze-params-name-list \
#    "'(^|\.)self_attn\.indexer\.'" \
#    "'(^|\.)visual\.'" \
#    "'(^|\.)ple\.'"
#)

[ "${FREEZE_INDEXER_VISUAL:-1}" != "0" ] && FREEZE_PARITY_ARGS=(
    --freeze-params-name-list \
    "'(^|\.)self_attn\.indexer\.'" \
    "'(^|\.)visual\.'" \
    "'(^|\.)ngram_embedding\.'"
)

#SFT_ARGS=(
#   --loss-type sft
#   --prompt-data "${PROMPT_DATA}"
#   --input-key messages
#   --multimodal-keys '{"image":"images"}'
#   --global-batch-size 32
#   --use-dynamic-batch-size
#   --sft-oversize-strategy keep
#   --calculate-per-token-loss
#   --balance-data
#   --per-rank-fetch
#   --sft-prefetch-num-workers 16
#   --sft-prefetch-buffer-size 256
#   --apply-chat-template
#   --apply-chat-template-kwargs '{"add_generation_prompt":false}'
#   --image-max-token-num 128
#   --sft-invalid-multimodal-strategy skip
#   --seed 1234
#   "${PER_TOKEN_LOSS_FLAG[@]}"
#   "${FREEZE_PARITY_ARGS[@]}"
#)

SFT_ARGS=(
   --loss-type sft
   --prompt-data "${PROMPT_DATA}"
#  --conversation-key-map '{"from":"role","value":"content","human":"user","gpt":"assistant"}'
   --input-key messages
   --apply-chat-template
   --apply-chat-template-kwargs '{"add_generation_prompt":false,"enable_thinking":false,"preserve_thinking":true,"add_non_thinking_prefix":true}'
   --multimodal-keys '{"image":"images"}'
   --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-256}"
   --global-batch-size 32
   --sft-invalid-multimodal-strategy skip
   --rollout-max-context-len 16384
   --calculate-per-token-loss
   --seq-length 32768
   --use-dynamic-batch-size
   --sft-oversize-strategy skip
   --balance-data
   --per-rank-fetch
   --sft-prefetch-num-workers 16
   --data-pad-size-multiplier 128
   --sft-train-data-prefetch
   --sft-prefetch-buffer-size 2048
   --seed 1234
   "${PER_TOKEN_LOSS_FLAG[@]}"
   "${FREEZE_PARITY_ARGS[@]}"
)

EVAL_ARGS=(
    #--eval-size 0.1
    #--eval-interval 20
)

MISC_ARGS=(
   --colocate
#   --use-health-check
)

mkdir -p log

ray job submit ${RAY_NO_WAIT:+--no-wait} --address="http://${HOST_IP}:8265" \
   ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 -m relax.entrypoints.train \
   --resource '{"sft": [1, 0], "actor": [1, 128]}' \
   --nnodes 8 \
   --num-gpus-per-node 16 \
   --sft-max-in-flight-steps 4 \
   --num-data-storage-units 8 \
   "${BACKEND_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${SFT_ARGS[@]}" \
   "${EVAL_ARGS[@]}" \
   "${MISC_ARGS[@]}"  2>&1 | tee ${LOG_PATH}
