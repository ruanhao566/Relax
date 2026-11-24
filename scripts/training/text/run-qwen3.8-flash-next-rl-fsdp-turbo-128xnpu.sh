#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen3.8-Flash-Next full-layer GRPO on the OpenR1MM multimodal dataset, with PLE and MTP, 8 nodes x 16 NPUs.
# Set MASTER_ADDR, HOST_IP, POD_NAME, HCCL_SOCKET_IFNAME, HF_CHECKPOINT and DATA_DIR.
# Launch on each node, or submit on the head of an existing dedicated Ray cluster.

set -ex
set -o pipefail
ulimit -n 65535
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source "$(command -v hyper_multicore_set_env.bash)"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX="${RELAX:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
export FSDPTURBO_DIR="${FSDPTURBO_DIR:-/root/FSDPTurbo}"
export SGLANG_DIR="${SGLANG_DIR:-/root/sglang}"
export PYTHONPATH="$RELAX:$FSDPTURBO_DIR:$SGLANG_DIR/python:/root/Megatron-Bridge/src:/root/MindSpeed:/root/Megatron-LM:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:?Set HCCL_SOCKET_IFNAME to the inter-node interface}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${HCCL_SOCKET_IFNAME}}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-${HCCL_SOCKET_IFNAME}}"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp}" RAY_NO_WAIT="${RAY_NO_WAIT:-1}"
export USE_CLEARML="${USE_CLEARML:-0}" NUM_ROLLOUT="${NUM_ROLLOUT:-2}"
export EXP_NAME="${EXP_NAME:-qwen3.8-flash-next-full-ple-mtp-128xnpu}"
export SAVE_DIR="${SAVE_DIR:-${RELAX}/checkpoints}"
export LOG_DIR="${LOG_DIR:-${RELAX}/log/turbo}"
export MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR to the Ray head address}"
export RAY_OVERRIDE_JOB_RUNTIME_ENV=1 WORLD_SIZE=8 NUM_NPUS=16
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${SCRIPT_DIR}/../../entrypoint/local-npu-multinode.sh"
fi
RAY_API_SERVER_ADDRESS="${RAY_API_SERVER_ADDRESS:-http://${MASTER_ADDR}:8265}"
MODEL_DIR="${MODEL_DIR:-${HOME}/models}"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR}/Qwen3.8-Flash-Next}"
# OpenR1MM multimodal dataset: the same converted parquet as the Blackwell recipe.
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the OpenR1MM dataset root}"
PROMPT_SET="${PROMPT_SET:-${DATA_DIR}/multimodal-open-r1-8k-verified/data/train-00000-of-00001_converted_noextract.parquet}"
TURBO_CONFIG="${TURBO_CONFIG:-${SCRIPT_DIR}/../../../configs/turbo_config/qwen3_8_flash_next_rl.yaml}"
export PROJECT_NAME="${PROJECT_NAME:-Relax/rl/openr1mm}"
now=$(date "+%Y%m%d-%H%M%S")
SUBMISSION_ID="${SUBMISSION_ID:-${EXP_NAME}-${now}}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/${SUBMISSION_ID}.log}"
for required in "${HF_CHECKPOINT}/config.json" "${PROMPT_SET}" "${TURBO_CONFIG}"; do
    [[ -f "${required}" ]] || { echo "Missing file: ${required}" >&2; exit 1; }
done

MODEL_OVERRIDE=$(python3 - "${HF_CHECKPOINT}/config.json" "${TURBO_CONFIG}" <<'PY'
import json
import sys

import yaml

with open(sys.argv[1], encoding="utf-8") as f:
    config = json.load(f)
text = config.get("text_config", config)
if config.get("model_type") != "qwen4_exp":
    raise ValueError("Expected a Qwen3.8-Flash-Next qwen4_exp checkpoint")
with open(sys.argv[2], encoding="utf-8") as f:
    model = yaml.safe_load(f)["model"]
layers = int(model["num_hidden_layers"] or text["num_hidden_layers"])
if text["num_hidden_layers"] < layers:
    raise ValueError("Checkpoint has fewer language layers than the Turbo config")

override = dict(num_hidden_layers=layers, ple_layer_ids=model["ple_layer_ids"],
                mtp_num_layers=model["mtp_num_layers"], number_of_conv_states=1)
if text.get("layer_types") is not None:
    override["layer_types"] = text["layer_types"][:layers]
print(json.dumps({"text_config": override} if "text_config" in config else override))
PY
)

export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-61300-61450}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61500-61650}"
export ASCEND_COREDUMP_SIGNAL=none
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ACLNN_CACHE_LIMIT=100000
export STREAMS_PER_DEVICE=32
export ASCEND_USE_FIA=1
export RAY_DEDUP_LOGS=0
export PYTHONUNBUFFERED=1
export SGLANG_QSA_EXPAND_NATIVE_MIN_ROWS=1073741824
export SGLANG_SKIP_FREEZE_GC=1
# Megatron numerics parity for the training engine: FP32 router scores and
# FP32 rotary frequencies (defaults are on; export so they reach Ray workers).
export RELAX_SFT_ROUTER_FP32="${RELAX_SFT_ROUTER_FP32:-1}"
export RELAX_SFT_ROPE_FP32="${RELAX_SFT_ROPE_FP32:-1}"
# Match the Blackwell recipe: no VLM cache in the colocated rollout engines.
export SGLANG_VLM_CACHE_SIZE_MB=0

[ "${FREEZE_INDEXER_VISUAL:-1}" != "0" ] && FREEZE_PARITY_ARGS=(
    --freeze-params-name-list \
    "'(^|\.)self_attn\.indexer\.'" \
    "'(^|\.)visual\.'" \
    "'(^|\.)ngram_embedding\.'"
)
BACKEND_ARGS=(
    --train-backend fsdp_turbo --turbo-config "${TURBO_CONFIG}"
    --max-tokens-per-gpu 2048 --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-1073741824}"
    "${FREEZE_PARITY_ARGS[@]}"
)
CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --load "${SAVE_DIR}/${EXP_NAME}" --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval 100 --max-actor-ckpt-to-keep 2
)
# Match the Qwen3.5 OpenR1MM system prompt verbatim.
SYSTEM_PROMPT="A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>"

ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_SET}" --input-key prompt --label-key label
    --multimodal-keys '{"image":"image"}'
    --apply-chat-template
    --apply-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"medium"}'
    --system-prompt "${SYSTEM_PROMPT}"
    --rollout-shuffle --rm-type openr1mm_accuracy_format
    --num-rollout "${NUM_ROLLOUT:-1000}"
    --rollout-batch-size 32 --n-samples-per-prompt 4 --global-batch-size 128
    --rollout-max-prompt-len 1024 --rollout-max-response-len 256
    --rollout-max-context-len 2048 --rollout-temperature 1
    --balance-data
)

# Mirror the Megatron GRPO recipe: recompute old log-probs on the training
# engine (no --use-rollout-logprobs; it is mutually exclusive with --use-tis),
# global token-mean loss, vanilla TIS + mismatch metrics, and frozen QSA
# indexer / PLE tables.
GRPO_ARGS=(
    --advantage-estimator grpo --calculate-per-token-loss
    --kl-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.28
    --use-tis --get-mismatch-metrics
    --custom-tis-function-path relax.backends.fsdp_turbo.model_utils.vanilla_tis_function
)
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 16
    --sglang-device npu --sglang-attention-backend ascend
    --sglang-dtype bfloat16 --sglang-mamba-ssm-dtype bfloat16
    --sglang-json-model-override-args "${MODEL_OVERRIDE}"
    --sglang-load-format dummy
    --sglang-mem-fraction-static 0.35
    --sglang-max-running-requests 8 --sglang-context-length 2048
    --sglang-chunked-prefill-size 2048 --sglang-max-prefill-tokens 2048
    --sglang-disable-radix-cache --sglang-disable-cuda-graph
    --sglang-pp-size 1 --sglang-dp-size 1 --sglang-ep-size 1
    --sglang-speculative-algorithm EAGLE
    --sglang-speculative-num-steps 1 --sglang-speculative-eagle-topk 1
    --sglang-speculative-num-draft-tokens 2
    --sglang-mamba-radix-cache-strategy extra_buffer
    --sglang-router-policy round_robin
)
WANDB_ARGS=()
if [[ "${USE_CLEARML:-1}" == 1 ]]; then
    WANDB_ARGS=(--use-clearml --use-metrics-service
        --tb-project-name "${PROJECT_NAME}" --tb-experiment-name "${EXP_NAME}-${now}")
fi
mkdir -p "${LOG_DIR}" "$(dirname -- "${LOG_FILE}")"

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
    "SGLANG_QSA_EXPAND_NATIVE_MIN_ROWS", "SGLANG_SKIP_FREEZE_GC", "SGLANG_VLM_CACHE_SIZE_MB",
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
    --submission-id "${SUBMISSION_ID}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"actor": [1, 128], "rollout": [1, 128]}' \
    --nnodes 8 --num-gpus-per-node 16 --colocate --max-staleness 0 \
    --skip-eval-before-train \
    "${BACKEND_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}" \
    "${GRPO_ARGS[@]}" "${SGLANG_ARGS[@]}" "${WANDB_ARGS[@]}" \
    2>&1 | tee "${LOG_FILE}"
if [[ -n "${RAY_NO_WAIT}" ]]; then
    nohup ray job logs --address="${RAY_API_SERVER_ADDRESS}" --follow "${SUBMISSION_ID}" \
        >>"${LOG_FILE}" 2>&1 </dev/null &
    echo "$!" >"${LOG_FILE}.follower.pid"
fi
