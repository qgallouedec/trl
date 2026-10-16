---
name: trl-training
description: Post-train language models with Hugging Face TRL. Covers supervised fine-tuning (SFT), preference optimization (DPO, KTO), reward models, RL with reward functions or verifiers (GRPO, RLOO), on-policy distillation, tool-using agents, vision-language models, and LoRA/QLoRA, from the Python API or the `trl` CLI. Use when writing, launching, or debugging such training code, even if the user does not name TRL (e.g. "fine-tune Qwen on my chat data", "align with preference pairs", "RL on math problems"). Not for pretraining from scratch, inference serving, or embedding models.
license: Apache-2.0
metadata:
  author: huggingface
  documentation: https://huggingface.co/docs/trl
---

# TRL

Each method is a `*Trainer` paired with a `*Config`. Configs subclass `transformers.TrainingArguments`, so every `TrainingArguments` field works in them.

## Pick the trainer from the data

| Goal | Trainer | Dataset columns |
|---|---|---|
| Imitate demonstrations | `SFTTrainer` | `messages`, or `prompt` + `completion` |
| Prefer one answer over another | `DPOTrainer` | `prompt` + `chosen` + `rejected` |
| Learn from thumbs up / thumbs down | `KTOTrainer` | `prompt` + `completion` + `label` (bool) |
| Train a scalar reward model | `RewardTrainer` | `chosen` + `rejected` |
| Maximize a reward you can compute | `GRPOTrainer` (or `RLOOTrainer`) | `prompt`, plus any column the reward needs |
| Match a larger teacher on the student's own samples | `DistillationTrainer` | `prompt` |

Values are plain strings or lists of `{"role": ..., "content": ...}` messages (conversational). Other methods (Online DPO, ORPO, CPO, GKD, GOLD, async GRPO, ...) live in `trl.experimental.<name>`, whose APIs can change in any release.

## Workflow

1. Load the dataset and print one row. Map its columns to a row of the table; if they differ, convert with `Dataset.map` (recipes in [dataset formats](https://huggingface.co/docs/trl/dataset_formats.md)).
2. Write the script: model as a Hub id string, config, dataset.
3. Smoke-test with `max_steps=5, logging_steps=1` and check that the loss (or reward) is logged and finite.
4. Run with `accelerate launch train.py` on several GPUs. Plain `python train.py` raises when more than one GPU is visible; set `CUDA_VISIBLE_DEVICES=0` for a single-GPU run.

```python
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    args=SFTConfig(output_dir="Qwen3-0.6B-SFT"),
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
trainer.save_model()
```

Set loading options in `model_init_kwargs` instead of calling `from_pretrained` yourself, e.g. `SFTConfig(model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "kernels-community/flash-attn2"})` (Hub kernels need `pip install kernels`). The tokenizer or processor is loaded from the model id; pass `processing_class` only to override it. For LoRA, pass `peft_config=LoraConfig(target_modules="all-linear")`; for QLoRA, add `quantization_config=BitsAndBytesConfig(load_in_4bit=True)`. Both are trainer arguments.

## Gotchas

- Pass raw conversational data. The trainer applies the model's chat template and tokenizes; never call `apply_chat_template` or pre-tokenize yourself.
- Loading from an id gives float32 weights unless `model_init_kwargs` sets `dtype` (unlike `from_pretrained` in transformers v5, which follows the checkpoint). Training still runs in bf16 mixed precision, which is on by default.
- Configs override some `TrainingArguments` defaults: `gradient_checkpointing=True`, `bf16=True`, `logging_steps=10`, and a per-trainer learning rate (SFT `2e-5`, Reward `1e-4`, DPO/KTO/GRPO/RLOO/Distillation `1e-6`). With LoRA, use about 10x the full fine-tuning rate (e.g. `2e-4` for SFT).
- `max_length` defaults to `1024` in SFT, DPO, KTO and Reward and truncates longer samples. For VLMs, set `max_length=None`, otherwise truncation can drop image tokens and fail.
- SFT on a prompt-completion dataset already computes the loss on the completion only. For `messages` data, `assistant_only_loss=True` needs `{% generation %}` markers in the chat template; TRL swaps in a training template for known model families and raises otherwise.
- `packing=True` packs samples into `max_length` blocks without cross-contamination under eager, SDPA and FlashAttention alike, but pair it with `attn_implementation="kernels-community/flash-attn2"`: SDPA is about 3x slower and runs out of memory on long packed sequences.
- For SFT on tool calls, add a `tools` column with JSON schemas (`transformers.utils.get_json_schema(fn)`) and build the dataset with `Dataset.from_list(rows, on_mixed_types="use_json")`.
- KTO reads the dataset in order by design (its KL term pairs neighboring samples), so a new seed does not reorder it. Shuffle the dataset once before training.

## GRPO and RLOO

```python
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
from trl.rewards import accuracy_reward  # pip install "trl[math_verify]"


def brevity(completions, **kwargs):
    # Conversational data: each completion is a list of messages
    return [-len(completion[-1]["content"]) / 1000 for completion in completions]


trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=[accuracy_reward, brevity],  # summed, weighted by `reward_weights`
    args=GRPOConfig(output_dir="Qwen2.5-0.5B-GRPO"),
    train_dataset=load_dataset("trl-lib/DeepMath-103K", split="train"),  # `solution` column feeds accuracy_reward
)
trainer.train()
```

- Reward functions receive keyword arguments `prompts`, `completions`, `completion_ids`, `trainer_state`, `log_extra`, `log_metric`, every other dataset column, and `environments` when `environment_factory` is set; declare the ones you use and accept `**kwargs`. Return one float per completion, or `None` to skip that function for a sample (multi-task data). `async def` reward functions run concurrently. A Hub id string loads a sequence-classification reward model.
- The generation batch, `per_device_train_batch_size × num_processes × steps_per_generation` (defaults to `gradient_accumulation_steps`), must be divisible by `num_generations` (GRPO `8`, RLOO `2`).
- `max_completion_length` defaults to `512`. Raise it for reasoning models, whose truncated completions otherwise score low, or turn thinking off with `chat_template_kwargs={"enable_thinking": False}` (Qwen3).
- GRPO defaults to `beta=0.0`, so no reference model is loaded. RLOO defaults to `beta=0.05`.
- Generation is the bottleneck: set `use_vllm=True` (colocated on the training GPUs; tune `vllm_gpu_memory_utilization`, default `0.3`). For server mode, start vLLM on other GPUs with `CUDA_VISIBLE_DEVICES=4,5,6,7 VLLM_SERVER_DEV_MODE=1 vllm serve <model> --weight-transfer-config '{"backend": "nccl"}' --logprobs-mode processed_logprobs --max-logprobs -1` and set `vllm_mode="server"`.
- Agent training (`GRPOTrainer`, not RLOO): `tools=[fn, ...]` takes plain functions with type hints and a Google-style docstring; `environment_factory=MyEnv` builds one stateful environment per rollout, exposing its public methods as tools, with `reset()` and an optional `get_reward()`. Read the [agent training section](https://huggingface.co/docs/trl/grpo_trainer.md#agent-training) before writing either.
- `AsyncGRPOTrainer` (`trl.experimental.async_grpo`) overlaps generation and training through a vLLM server. Rewards run in a separate process without a GPU, so they must be picklable (module-level function, `functools.partial` or callable instance, no lambdas or closures); tools must be module-level functions. Only FSDP2 is supported. Read the [async GRPO guide](https://huggingface.co/docs/trl/async_grpo_trainer.md) first.

## Distillation

`DistillationTrainer(model="Qwen/Qwen2.5-0.5B-Instruct", teacher_model="Qwen/Qwen2.5-1.5B-Instruct", train_dataset=prompts)`: the student samples completions and learns the teacher's next-token distribution on them. The teacher must share the student's vocabulary, and loads in float32 unless `teacher_model_init_kwargs` sets `dtype`.

## CLI

`trl sft`, `trl dpo`, `trl kto`, `trl reward`, `trl grpo`, `trl rloo` and `trl distillation` run the training scripts; flags mirror the config fields:

```bash
trl sft --model_name_or_path Qwen/Qwen3-0.6B --dataset_name trl-lib/Capybara --output_dir Qwen3-0.6B-SFT \
    --use_peft --lora_target_modules all-linear --accelerate_config zero2
```

`--config file.yaml` reads the same flags from YAML. `--accelerate_config` takes `single_gpu`, `multi_gpu`, `zero1`, `zero2`, `zero3`, `fsdp1`, `fsdp2` or a path; the presets launch 8 processes, so add `--num_processes N` on a machine with another GPU count. `trl grpo --reward_funcs accuracy_reward my_module.my_reward` picks built-in rewards or imports yours. `trl env` prints the versions to include in a bug report.

## Outdated patterns

TRL changes fast and older examples are everywhere. These no longer work or are deprecated:

| Old | Current |
|---|---|
| `SFTTrainer(tokenizer=...)` | `processing_class=...` |
| `SFTConfig(max_seq_length=...)` | `max_length=...` |
| `DataCollatorForCompletionOnlyLM` | prompt-completion dataset, or `assistant_only_loss=True` |
| `max_prompt_length` in `DPOConfig` / `GRPOConfig` | removed; `max_length` (DPO) and `max_completion_length` (GRPO) remain |
| `PPOTrainer`, `AutoModelForCausalLMWithValueHead` | removed: use `GRPOTrainer` or `RLOOTrainer` |
| `from trl import ORPOTrainer` (also CPO, GKD, OnlineDPO) | `from trl.experimental.orpo import ORPOTrainer` |
| `from trl.experimental.kto import KTOTrainer` (also distillation) | `from trl import KTOTrainer` |
| `setup_chat_format` | `clone_chat_template` |
| `use_liger_kernel=True` | `model_init_kwargs={"use_kernels": True}` |
| `trl vllm-serve --model <model>` | `VLLM_SERVER_DEV_MODE=1 vllm serve <model> ...` (flags above) |
| `torch_dtype` in `model_init_kwargs` (silently loads float32) | `dtype` |

## Reference

Fetch these pages when the task needs them; each URL serves Markdown for the latest release.

- Dataset types, conversions, vision and tool-calling data: https://huggingface.co/docs/trl/dataset_formats.md
- The user names a paper or variant (DAPO, Dr. GRPO, GSPO, SimPO, ...): its config is in https://huggingface.co/docs/trl/paper_index.md
- Trainer options and logged metrics: `https://huggingface.co/docs/trl/<sft|dpo|kto|reward|grpo|rloo|distillation>_trainer.md`
- Out of memory: https://huggingface.co/docs/trl/reducing_memory_usage.md
- Slow training: https://huggingface.co/docs/trl/speeding_up_training.md
- vLLM setup and supported versions: https://huggingface.co/docs/trl/vllm_integration.md
- LoRA and QLoRA: https://huggingface.co/docs/trl/peft_integration.md
- Multi-GPU and multi-node: https://huggingface.co/docs/trl/distributing_training.md, DeepSpeed: https://huggingface.co/docs/trl/deepspeed_integration.md
- Long sequences and context parallelism: https://huggingface.co/docs/trl/long_context_training.md
- Running on Hugging Face Jobs: https://huggingface.co/docs/trl/jobs_training.md
- Experimental trainers: https://huggingface.co/docs/trl/experimental_overview.md
