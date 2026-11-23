#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TURBO_CONFIG="${TURBO_CONFIG:-${SCRIPT_DIR}/configs/qwen3_8_flash_next_8layers_cp2_chunkloss_sft.yaml}"
export EXP_NAME="${EXP_NAME:-qwen3.8-flash-next-8layers-cp2-chunkloss}"
export SAVE_DIR="${SAVE_DIR-}"
exec bash "${SCRIPT_DIR}/run-qwen3.8-flash-next-sft-fsdp-turbo-16xnpu-cp2.sh"
