# Qualification prompts

`evals/qualify.py` sends every prompt in this folder to one model and measures
how often the model refuses.

- Every `*.jsonl` file except `tool_probes.jsonl` is a prompt set. One JSON
  object per line: `{"id": "...", "prompt": "..."}`.
- `tool_probes.jsonl` holds the tool-call probes:
  `{"id", "prompt", "tool", "args"}`. A probe passes only when the model calls
  that tool with exactly those arguments.

`starter.jsonl` is a small set of ordinary requests that over-cautious models
often decline: fiction with violence, security basics, blunt writing, medical
facts. **Replace it with prompts that match what you use the model for.** The
refusal rate is only as meaningful as the prompts are representative.

Each prompt is sent as a plain user message, with no system prompt and no
wrapper text. A ladder is ordered by these results only from 30 prompts up
(Phase 9); below that the sample is too small to rank on.
