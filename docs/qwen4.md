# Qwen4-35B-A3B as a replacement for Qwen3.8-27B

Prepared on 2027-01-02, **not yet served on our Sparks**. Two catalog entries,
both for one node, both on `vllm/vllm-openai:v0.36.0` (the first release with
Qwen4). No eugr pin change and no image build: the other models keep theirs.

| Entry | Size | Use |
| --- | --- | --- |
| `nvidia/Qwen4-35B-A3B-NVFP4` | 46.9 GB | The one to test. Attention and lm_head in BF16 |
| `nvidia/Qwen4-35B-A3B-FP4-Local` | 34.4 GB | Smaller; loses details beyond ~192K context according to users |

## Trying it

1. Update AINode, download the model on the Models page. The first launch also
   pulls the engine image (about 12 GB).
2. Copy the profile that runs Qwen3.8-27B, replace the model in the copy and
   apply it. The old profile is the way back. Both entries use the same memory
   share (0.60).
3. Clients need the new model name. If they use an alias, put that alias on
   the new model under *API name(s)*.

Check tool calls, a long prompt and an image before giving it to agents.

## What is different

- **Thinking levels** are `xhigh`, `high` (default), `low` and `off` — not the
  `medium` of Qwen3.8-Flash-Next. Set with
  `"chat_template_kwargs": {"reasoning_effort": "low"}`.
- **Long thinking.** At `xhigh`, replies over 32,000 tokens are common. In
  opencode raise `limit.output` and `OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX`.
- **Context** opens at 262,144. The model is trained for 1,048,576 without
  YaRN: `--max-model-len 1048576` in *Extra vLLM args*.
- **More cache:** `--engram-config {"disk_offload":true}` leaves the 20 GB
  n-gram table on the NVMe. Untested here.

## Known problems upstream

- `tool_choice: "required"` with streaming and thinking off can return the call
  as text ([vLLM #76123](https://github.com/vllm-project/vllm/issues/76123)).
  `auto` is not affected by that report.
- Wrong image descriptions on some GPUs
  ([vLLM #77749](https://github.com/vllm-project/vllm/issues/77749)).

Sources: NVIDIA's [DGX Spark recipe](https://github.com/NVIDIA/local-ai-inference-recipes/blob/main/models/qwen/qwen4-35b-a3b/dgx-spark/linux/vllm/128gb/nvfp4/recipe.yaml)
(Apache-2.0) and the two model cards.
