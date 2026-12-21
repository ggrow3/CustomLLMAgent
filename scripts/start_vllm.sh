#!/usr/bin/env bash
# Serve a model with vLLM's OpenAI-compatible server. Run this under WSL2
# (vLLM supports Linux only; it does not run on Windows natively).
#
#   MODEL=<hugging-face-id-or-directory-of-weights> scripts/start_vllm.sh [more vllm flags]
#
# Install vLLM first, inside WSL, as its documentation says
# (https://docs.vllm.ai, "Installation"). This script only starts it.
#
# The server listens on 127.0.0.1 only. From Windows it is reached as
# http://localhost:PORT/v1 (WSL2 forwards localhost), which is what `base_url`
# of the model in config/mixes.yaml should say.
#
# Settings, all from the environment:
#
#   MODEL              required. No model is shipped or assumed.
#   PORT               default 8000
#   SERVED_MODEL_NAME  the name requests use (`model:` in mixes.yaml); default: MODEL
#   MAX_MODEL_LEN      the context length to serve; default: from the model's config.
#                      Set `context_window` in mixes.yaml to the same number.
#   TOOL_CALL_PARSER   the parser for this model's tool calls, as vLLM's "Tool Calling"
#                      page names it. Required for tool calls: without it the planner
#                      and executor roles cannot use this model.
#   CHAT_TEMPLATE      path to a chat template, when the model's own is wrong
#   VLLM_API_KEY       when set, the server requires it; put the same value in the
#                      variable that the model's `api_key_env` names
#   GPU_MEMORY_UTILIZATION   fraction of GPU memory to use; default: vLLM's own

set -eu

if [ -z "${MODEL:-}" ]; then
  echo "start_vllm: MODEL is not set. Usage: MODEL=<hugging-face-id-or-directory> scripts/start_vllm.sh" >&2
  exit 2
fi
if ! command -v vllm >/dev/null 2>&1; then
  echo "start_vllm: the vllm command was not found. Install vLLM inside WSL first (https://docs.vllm.ai)." >&2
  exit 2
fi

args=(serve "$MODEL" --host 127.0.0.1 --port "${PORT:-8000}")
[ -n "${SERVED_MODEL_NAME:-}" ] && args+=(--served-model-name "$SERVED_MODEL_NAME")
[ -n "${MAX_MODEL_LEN:-}" ] && args+=(--max-model-len "$MAX_MODEL_LEN")
[ -n "${CHAT_TEMPLATE:-}" ] && args+=(--chat-template "$CHAT_TEMPLATE")
[ -n "${GPU_MEMORY_UTILIZATION:-}" ] && args+=(--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
[ -n "${VLLM_API_KEY:-}" ] && args+=(--api-key "$VLLM_API_KEY")
if [ -n "${TOOL_CALL_PARSER:-}" ]; then
  args+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER")
else
  echo "start_vllm: TOOL_CALL_PARSER is not set, so the server will not return tool calls." >&2
fi

echo "start_vllm: vllm ${args[*]} $*" | sed "s/--api-key [^ ]*/--api-key ***/" >&2
exec vllm "${args[@]}" "$@"
