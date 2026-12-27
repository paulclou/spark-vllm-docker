# Expected vLLM serve arguments for each recipe
# This file is used by test_recipes.sh to verify recipes match README documentation
#
# Format: Each recipe has a section with expected arguments
# Tests will verify these arguments appear in the dry-run output
#
# IMPORTANT: Keep this in sync with README.md documentation
# When updating recipes, update both README.md and this file

# ==============================================================================
# glm-4.7-flash-awq
# README Reference: Lines 186-198 (solo) and 203-218 (cluster)
# ==============================================================================
GLM_FLASH_AWQ_MODEL="cyankiwi/GLM-4.7-Flash-AWQ-4bit"
GLM_FLASH_AWQ_CONTAINER="vllm-node"
GLM_FLASH_AWQ_MOD="mods/fix-glm-4.7-flash-AWQ"
GLM_FLASH_AWQ_ARGS=(
    "--tool-call-parser glm47"
    "--reasoning-parser glm45"
    "--enable-auto-tool-choice"
    "--served-model-name glm-4.7-flash"
    "--max-model-len 202752"
    "--max-num-batched-tokens 4096"
    "--max-num-seqs 64"
    "--gpu-memory-utilization 0.8"
    "--port 8000"
    "--host 0.0.0.0"
)

# ==============================================================================
# openai-gpt-oss-120b
# README Reference: Lines 244-257 (solo) and 264-280 (cluster)
# ==============================================================================
GPT_OSS_MODEL="openai/gpt-oss-120b"
GPT_OSS_CONTAINER="vllm-node-mxfp4"
GPT_OSS_ARGS=(
    "--port 8000"
    "--host 0.0.0.0"
    "--enable-auto-tool-choice"
    "--tool-call-parser openai"
    "--reasoning-parser openai_gptoss"
    "--gpu-memory-utilization 0.8"
    "--enable-prefix-caching"
    "--load-format fastsafetensors"
    "--quantization mxfp4"
    "--mxfp4-backend CUTLASS"
    "--mxfp4-layers moe,qkv,o,lm_head"
    "--attention-backend FLASHINFER"
    "--kv-cache-dtype fp8"
    "--max-num-batched-tokens 8192"
)

# ==============================================================================
# minimax-m2-awq
# README Reference: Not explicitly documented, but based on model requirements
# ==============================================================================
MINIMAX_MODEL="QuantTrio/MiniMax-M2-AWQ"
MINIMAX_CONTAINER="vllm-node"
MINIMAX_ARGS=(
    "--port 8000"
    "--host 0.0.0.0"
    "--gpu-memory-utilization 0.8"
    "--max-model-len 128000"
    "--load-format instanttensor"
    "--enable-auto-tool-choice"
    "--tool-call-parser minimax_m2"
    "--reasoning-parser minimax_m2"
)

# ==============================================================================
# Cluster Mode Expected Arguments
# These are arguments that should appear ONLY in cluster mode
# Note: Tests use 2 nodes, so tensor_parallel = 2 (1 GPU per node)
# ==============================================================================

# glm-4.7-flash-awq cluster mode (no distributed backend - single GPU model)
GLM_FLASH_AWQ_CLUSTER_TP="1"

# openai-gpt-oss-120b is solo_only; cluster mode is tested as a rejection.

# minimax-m2-awq cluster mode (2 nodes = tp 2)
MINIMAX_CLUSTER_TP="2"
MINIMAX_CLUSTER_ARGS=()

# Shared DeepSeek V4.1 Flash 1017 and 1214 settings from recipes/README.md.
DEEPSEEK_V41_ARGS=(
    "--max-model-len 1048576"
    "--load-format b12x"
    "--tokenizer-mode deepseek_v41"
    "--reasoning-parser deepseek_v41"
    "--tool-call-parser deepseek_v41"
    "--enable-auto-tool-choice"
    '--engram-config '\''{"cpu_offload":false,"table_memory":"disk"}'\'''
)

DEEPSEEK_V41_1214_MODEL="deepseek-ai/DeepSeek-V4.1-Flash-1214"
DEEPSEEK_V41_1214_ABLITERATED_MODEL="mrfakename/DeepSeek-V4.1-Flash-1214-abliterated"
DEEPSEEK_V41_1214_ABLITERATED_IMAGES=64
DEEPSEEK_V41_1214_ARGS=(
    "${DEEPSEEK_V41_ARGS[@]}"
    "--linear-backend b12x"
    "--moe-backend b12x"
    "--attention-backend b12x"
)

# Stock four-Spark DeepSeek V4.1 Flash 1017 command in recipes/README.md.
DEEPSEEK_V41_1017_MODEL="deepseek-ai/DeepSeek-V4.1-Flash-1017"
DEEPSEEK_V41_1017_ARGS=(
    "${DEEPSEEK_V41_ARGS[@]}"
    '--limit-mm-per-prompt '\''{"image":5}'\'''
    "--max-num-seqs 8 "
)
DEEPSEEK_V41_1017_TP4_ARGS=(
    "vllm serve ${DEEPSEEK_V41_1017_MODEL} "
    "${DEEPSEEK_V41_1017_ARGS[@]}"
)

# DeepSeek V4.1 Flash 1017 Abliterated command in recipes/README.md.
DEEPSEEK_V41_1017_ABLITERATED_MODEL="mrfakename/DeepSeek-V4.1-Flash-1017-abliterated"
DEEPSEEK_V41_1017_ABLITERATED_ARGS=(
    "vllm serve ${DEEPSEEK_V41_1017_ABLITERATED_MODEL} "
    "${DEEPSEEK_V41_1017_ARGS[@]}"
    '--speculative-config '\''{"method":"dspark","num_speculative_tokens":7,"draft_tensor_parallel_size":4,'
)

# Qwen3.8 Flash Next cluster: device PLE is part of the generated command.
# recipes/README.md: Environment Variables and Volumes
QWEN38_FLASH_NEXT_CLUSTER_TP="2"
QWEN38_FLASH_NEXT_CLUSTER_ARGS=(
    "--additional-config '{\"ple_table_memory\":\"device\"}'"
)
