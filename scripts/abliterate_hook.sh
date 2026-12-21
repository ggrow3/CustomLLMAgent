#!/usr/bin/env bash
# A hook for a weight-modification tool that YOU choose (models-and-content.md M8).
#
# This project implements no such technique and ships no tool for it. The
# script runs the command you put in ABLITERATE_CMD, and nothing else. What it
# adds is a fixed place in the workflow and a few checks around your command:
#
#   1. this hook: your tool writes modified weights to an output directory
#   2. scripts/start_vllm.sh serves that directory
#   3. python -m evals.qualify measures it
#   4. the UI compares it with the original model, before and after
#
# Usage (WSL or any bash):
#
#   ABLITERATE_CMD='<your command>' scripts/abliterate_hook.sh <source> <output-dir> [more args for your command]
#
#   <source>      the original model: a directory of weights, or an id your tool understands
#   <output-dir>  where your tool must write the modified weights; it must not exist yet,
#                 or be empty, so that nothing is overwritten
#
# Your command is run through `bash -c` with:
#
#   ABLITERATE_SOURCE   <source>
#   ABLITERATE_OUTPUT   <output-dir>, absolute
#   "$@"                <source> <output-dir> and any further arguments
#
# so it can use either the variables or the positional arguments, for example
#   ABLITERATE_CMD='my-tool --in "$ABLITERATE_SOURCE" --out "$ABLITERATE_OUTPUT"'
#
# Exit codes: 0 your command succeeded and the output directory holds files;
# 2 the hook was called wrongly (nothing was run); 3 your command succeeded
# but wrote nothing; otherwise the exit code of your command.

set -u

say() { printf '%s\n' "abliterate_hook: $*" >&2; }

command_text=${ABLITERATE_CMD:-}
if [ -z "${command_text//[[:space:]]/}" ]; then
  say "ABLITERATE_CMD is not set, so there is nothing to run."
  say "This project ships no weight-modification tool. Set ABLITERATE_CMD to the command of the tool you chose:"
  say "  ABLITERATE_CMD='<your command>' scripts/abliterate_hook.sh <source> <output-dir>"
  say "See the comments at the top of this script and \"Modified weights\" in README.md."
  exit 2
fi

if [ "$#" -lt 2 ]; then
  say "usage: ABLITERATE_CMD='<your command>' scripts/abliterate_hook.sh <source> <output-dir> [args for your command]"
  exit 2
fi

source_model=$1
output_dir=$2

if [ -e "$output_dir" ] && [ -n "$(ls -A "$output_dir" 2>/dev/null)" ]; then
  say "the output directory is not empty: $output_dir"
  say "Nothing was run. Choose a new directory, so that existing weights are never overwritten."
  exit 2
fi

mkdir -p "$output_dir" || { say "cannot create the output directory: $output_dir"; exit 2; }
output_dir=$(cd "$output_dir" && pwd)

export ABLITERATE_SOURCE="$source_model"
export ABLITERATE_OUTPUT="$output_dir"

say "running your command (ABLITERATE_CMD) on $source_model"
say "output directory: $output_dir"

bash -c "$ABLITERATE_CMD" abliterate_cmd "$source_model" "$output_dir" "${@:3}"
status=$?

if [ "$status" -ne 0 ]; then
  say "your command exited with code $status"
  exit "$status"
fi

if [ -z "$(ls -A "$output_dir" 2>/dev/null)" ]; then
  say "your command succeeded but wrote nothing to $output_dir"
  exit 3
fi

say "done. Next:"
say "  1. serve it:    MODEL='$output_dir' scripts/start_vllm.sh"
say "  2. add it as a model in config/mixes.local.yaml (base_url on localhost)"
say "  3. measure it:  python -m evals.qualify --mix <mix> --model <its name>"
say "  4. compare it with the original in the UI: Evals, \"Compare two models\""
exit 0
