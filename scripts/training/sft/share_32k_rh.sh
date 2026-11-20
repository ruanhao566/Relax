#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Qwen3.8-Flash-Next (qwen4_exp) 12-layer SFT parity run, 16 NPUs.
#
# Usage:
#   bash scripts/training/sft/lz_perf_1112.sh
#
# Structure mirrors sft-fsdp-turbo.sh (Relax Ray orchestration). Differences:
#   - Model: Qwen3.8-Flash-Next — the fsdp_turbo actor detects qwen4_exp
#     configs and applies the full patch chain (QSA triton indexer, GDN/NPU
#     fused ops, MTP head, PLE n-gram CPU offload) before FSDPTurbo wrapping.
#   - fsdp_turbo package: the mjy/FSDPTurbo deployment (qwen3_8 support),
#     injected via PYTHONPATH ahead of any pip-installed fsdp_turbo —
#     override FSDPTURBO_DIR if it lives elsewhere on the cluster.
#   - Turbo plan: configs/turbo_config/lz_perf_1112.yaml (DP1/FSDP16/EP16).
#   - HF checkpoint and training data paths are placeholders — fill the TODOs
#     below before the first real run.
#
# Environment overrides:
#   FSDPTURBO_DIR   # optional FSDPTurbo source checkout
#   TURBO_CONFIG    # turbo yaml (default: configs/turbo_config/lz_perf_1112.yaml)
#   HF_CHECKPOINT   # Qwen3.8-Flash-Next HF checkpoint dir
#   DATA_DIR        # root of the training parquet files
#   RAY_ADDRESS     # dashboard URL for a prepared Ray environment
ray stop -f
set -ex
set -o pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
ulimit -n 65535


# export FSDPTURBO_DIR="/mnt/share/l30055792/fsdp_relax/mjy/test"
# export PYTHONPATH="$FSDPTURBO_DIR:${PYTHONPATH:-}"

# Verify which fsdp_turbo code will be loaded BEFORE submitting the job.
# This is the single source of truth — if the path is wrong, abort early.
# echo "[FSDPTURBO_VERIFY] FSDPTURBO_DIR=${FSDPTURBO_DIR}"
# echo "[FSDPTURBO_VERIFY] PYTHONPATH=${PYTHONPATH}"
# PYTHONPATH="${PYTHONPATH}" python3 -c "import fsdp_turbo; print('[FSDPTURBO_VERIFY] loaded from:', fsdp_turbo.__file__)" 2>/dev/null || echo "[FSDPTURBO_VERIFY] WARNING: fsdp_turbo not importable on head node, will be loaded inside Ray worker"

now=$(date "+%Y%m%d-%H%M")
echo 当前时间:${now}

TURBO_CONFIG="/mnt/share/l30055792/fsdp_relax/Relax1119/configs/turbo_config/share_32k_rh.yaml"
LOG_PATH="/mnt/share/l30055792/fsdp_relax/logs/turbo/32k_share-turbo-nople-${now}.log"
export TRITON_CACHE_DIR="/mnt/share/l30055792/fsdp_relax/triton_cache"

echo "==============" 2>&1 | tee "${LOG_PATH}"
cat "$0" 2>&1 | tee -a "${LOG_PATH}"
echo "==============" 2>&1 | tee -a "${LOG_PATH}"
cat "$TURBO_CONFIG" 2>&1 | tee -a "${LOG_PATH}"
echo "==============" 2>&1 | tee -a "${LOG_PATH}"

# --- Hardware auto-detect (mirrors mjy run.sh L11-19): NPU when the Ascend
# toolkit is present, CUDA GPU otherwise. One script, both platforms. ---
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-enp48s3u1u1}
    export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-enp48s3u1u1}
    export TP_SOCKET_IFNAME=${TP_SOCKET_IFNAME:-enp48s3u1u1}
    export ASCEND_COREDUMP_SIGNAL=none
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    export HCCL_HOST_SOCKET_PORT_RANGE=63000-63150
    export HCCL_NPU_SOCKET_PORT_RANGE=64000-64150
    # Match the mjy torchrun.sh reference env (see torchrun.sh L18-22):
    # - huge aclnn op-cache for 512 experts + GDN + QSA kernels
    # - expandable segments against NPU HBM fragmentation (needed by cpu_offload)
    # - long HCCL connect timeout: ranks finish from_pretrained at very different
    #   times on cold page cache (observed 15+ min skew), default 120s would abort
    export ACLNN_CACHE_LIMIT=100000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_CONNECT_TIMEOUT=7200
else
    # CUDA GPU: NCCL/gloo pick their own socket interface on a single node —
    # only export NCCL/GLOO/TP_SOCKET_IFNAME=<nic> yourself for multi-node.
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
    # Same expandable-segments rationale as the NPU branch: guards against VRAM
    # fragmentation under fsdp cpu_offload.
    # export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi

export PYTHONUNBUFFERED=1
export FSDP_DEBUG=${FSDP_DEBUG:-0}
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1} # old 2
export ASCEND_LAUNCH_BLOCKING=0

rm -rf "${TRITON_CACHE_DIR}"
mkdir -p "${TRITON_CACHE_DIR}"


# export NGRAM_VOCAB_SIZE_BASE=2000000

export RELAX_SFT_ROPE_FP32=1
export RELAX_SFT_ROUTER_FP32=1

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

# --- Explicit sources: Relax + FSDPTurbo ---
# Relax comes from this checkout; fsdp_turbo comes from the only_data/test tree
# (it carries the fused-op knobs: qhc/use_fused_cce/use_megamoe/...).
# Exported BEFORE the entrypoint is sourced so local-npu.sh / ray-job-npu.sh
# embed them into the job's RUNTIME_ENV_JSON PYTHONPATH. PYTHONPATH precedes
# site-packages, so this shadows any pip-installed fsdp_turbo. The paths must
# exist on every Ray node (shared mount).
# export RELAX_DIR="/mnt/share/l30055792/fsdp_relax/SFT/perf/Relax"
# export PYTHONPATH="${RELAX_DIR}:${PYTHONPATH:-}"
# export RELAX_DIR="/mnt/share/l30055792/fsdp_relax/SFT/perf/only_data/Relax"
# export FSDPTURBO_DIR="/mnt/share/l30055792/fsdp_relax/SFT/perf/only_data/test"
# export PYTHONPATH="${FSDPTURBO_DIR}:${RELAX_DIR}:${PYTHONPATH:-}"

# 930容器 老的relax + 新的fsdpturborn ok  
# 1118容器 新的relax + 新的fsdptorborn 
# 1118容器 新的relax + 容器自带的fsdptorborn  

# Auto-source local environment when not launched via an external entrypoint
# (local-npu.sh: Ray head with NPU visibility; local.sh: Ray head with
# --num-gpus, auto-counted from CUDA_VISIBLE_DEVICES).
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ] && [ -z "${RAY_ADDRESS:-}" ]; then
    if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
        source "${SCRIPT_DIR}/../../entrypoint/local-npu.sh"
    else    
        source "${SCRIPT_DIR}/../../entrypoint/local.sh"
    fi
fi

PROJECT_NAME="${PROJECT_NAME:=Relax/sft/qwen3.8}"
EXP_NAME=qwen3.8-flash-next-sft-fsdp-turbo-npu16-perf-1112

# data files (parquet/jsonl, OpenAI-messages or ShareGPT conversations).
# Override these to point at your dataset / model directories.
# DATA_DIR="${DATA_DIR:-/mnt/share/m00659926/data}"
# MODEL_DIR="${MODEL_DIR:-/mnt/share/weight}"
# HF_CHECKPOINT=${HF_CHECKPOINT:-${MODEL_DIR}/Qwen3.8-Flash-Next}
# SAVE_DIR="${SAVE_DIR:-${SCRIPT_DIR}/../../../checkpoints/sft-perf-1112}"
# LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/../../../log/turbo}"
# export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${SCRIPT_DIR}/../../../.cache/triton}"
TRAIN_FILES=(
    "'/mnt/share/l30055792/fsdp_relax/SFT/start/dataset/synth-exp63-seed42/train.parquet'"
)
PROMPT_DATA="[$(IFS=,; echo "${TRAIN_FILES[*]}")]"

BACKEND_ARGS=(
   --train-backend fsdp_turbo
   --turbo-config ${TURBO_CONFIG}
   --max-tokens-per-gpu 32768 # 32k
)

CKPT_ARGS=(
   --hf-checkpoint /mnt/share/l30055792/models/Qwen3.8-Flash-Next
#    --save /mnt/share/l30055792/models/Qwen3.8-Flash-Next-save-sft-fsdp-turbo-lyw-share
#    --save-interval 100000
   # --load ${SAVE_DIR}
   # --num-epoch 1
   --num-rollout ${NUM_ROLLOUT:-1000}
)

# Token-mean SFT loss (--calculate-per-token-loss), matching every megatron
# SFT recipe under scripts/training/sft: gradients and the logged train/loss
# follow mcore's per-token semantics.
# --freeze-params-name-list .*\.self_attention\.indexer\..* visual\. ple.key_proj.weight ple.value_proj.weight ple.norm_key.weight ple.norm_query.weight ple.norm_conv.weight ple.conv1d.weight
[ "${FREEZE_INDEXER_VISUAL:-1}" != "0" ] && FREEZE_PARITY_ARGS=(
   --freeze-params-name-list \
    "'(^|\.)self_attn\.indexer\.'" \
    "'(^|\.)visual\.'" \
    "'(^|\.)ple\.'"
)

SFT_ARGS=(
   --loss-type sft
   --prompt-data "${PROMPT_DATA}"
   --input-key conversations
   --multimodal-keys '{"image":"images"}'
   --conversation-key-map '{"from":"role","value":"content","human":"user","gpt":"assistant"}'
   --apply-chat-template
   --apply-chat-template-kwargs '{"add_generation_prompt":false}'
   --global-batch-size 32
   --image-max-token-num 128
   --sft-invalid-multimodal-strategy skip
   --rollout-max-context-len 32768 # 32k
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
   "${FREEZE_PARITY_ARGS[@]}"
)


MISC_ARGS=(
   --colocate
   --use-health-check
   --seed 1234
)

ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_ADDRESS:-http://${MASTER_ADDR}:8265}" \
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
   "${MISC_ARGS[@]}"  2>&1 | tee -a "${LOG_PATH}"
