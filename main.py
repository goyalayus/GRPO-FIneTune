
# %% [markdown]
# Title: GRPO fine-tuning with Unsloth on GSM8K (Colab-ready)
# - Installs: unsloth, vllm, trl, datasets
# - Loads: google/gemma-3-1b-it with Unsloth FastLanguageModel (4-bit)
# - Data: openai/gsm8k (main)
# - Rewards: correctness, integer, strict/soft XML format, XML tag counting
# - Trainer: TRL GRPOTrainer
# - Test: fast_generate with LoRA adapters
# - Save: merged_16bit, optional push to Hugging Face Hub
# References: HF LLM Course Ch.12 §6, TRL GRPO pages, GSM8K dataset card

# %% [markdown]
# 0) Environment setup

# %%
!pip -q install "unsloth>=2025.1.0" vllm "trl>=0.12.0" "datasets>=2.19.0" "transformers>=4.44.0" --upgrade
!pip -q install --upgrade pillow accelerate bitsandbytes

# %% [markdown]
# 1) Imports and Unsloth model loading

# %%
from unsloth import FastLanguageModel
import torch
import re
from datasets import load_dataset, Dataset
from typing import List, Dict, Any
from trl import GRPOConfig, GRPOTrainer

# Colab GPU check
assert torch.cuda.is_available(), "A GPU runtime is required. In Colab, go to Runtime > Change runtime type > T4 GPU."

# Configure model
max_seq_length = 1024        # can increase for longer reasoning traces
lora_rank = 32               # larger = potentially better, but more memory
model_name = "google/gemma-3-1b-it"  # aligns with the HF course example

# Load with Unsloth for fast fine-tuning and vLLM-compatible fast inference
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    load_in_4bit=True,          # 4-bit to save memory
    fast_inference=True,        # enable fast inference path
    max_lora_rank=lora_rank,
    gpu_memory_utilization=0.6, # reduce if OOM
)
# Prepare PEFT (LoRA) adapters
model = FastLanguageModel.get_peft_model(
    model,
    r=lora_rank,  # suggested: 8, 16, 32, 64, 128
    target_modules=[
        "q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj",
    ],  # remove some if OOM
    lora_alpha=lora_rank,
    use_gradient_checkpointing="unsloth",  # for long context finetuning
    random_state=3407,
)

# %% [markdown]
# 2) Data preparation (GSM8K: main configuration)

# %%
SYSTEM_PROMPT = """
Respond in the following format:
<reasoning>
...
</reasoning>
<answer>
...
</answer>
""".strip()

XML_COT_FORMAT = """\
<reasoning>
{reasoning}
</reasoning>
<answer>
{answer}
</answer>
"""

def extract_xml_answer(text: str) -> str:
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")
    return answer.strip()

def extract_hash_answer(text: str):
    if "####" not in text:
        return None
    return text.split("####")[1].strip()

def get_gsm8k_questions(split="train") -> Dataset:
    # openai/gsm8k main split is used in the HF course
    data = load_dataset("openai/gsm8k", "main")[split]  # train/test exist
    data = data.map(
        lambda x: {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": x["question"]},
            ],
            "answer": extract_hash_answer(x["answer"]),
        }
    )
    return data

dataset = get_gsm8k_questions("train")  # small steps by default; can subsample for speed
print(dataset)

# Info: GSM8K main has 7473 train and 1319 test examples; see dataset card. [16]

# %% [markdown]
# 3) Reward functions (format, integer, correctness, XML structure)

# %%
def correctness_reward_func(prompts, completions, answer, **kwargs) -> list[float]:
    # Completions is list[List[{"content": str, ...}]] with num_generations per prompt
    responses = [completion["content"] for completion in completions]
    q = prompts[-1]["content"] if prompts else ""
    extracted_responses = [extract_xml_answer(r) for r in responses]
    # Basic equality check to answer string
    return [2.0 if r == a else 0.0 for r, a in zip(extracted_responses, answer)]

def int_reward_func(completions, **kwargs) -> list[float]:
    responses = [completion["content"] for completion in completions]
    extracted_responses = [extract_xml_answer(r) for r in responses]
    return [0.5 if r.isdigit() else 0.0 for r in extracted_responses]

def strict_format_reward_func(completions, **kwargs) -> list[float]:
    pattern = r"^<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\n$"
    responses = [completion["content"] for completion in completions]
    matches = [re.match(pattern, r, flags=re.DOTALL) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def soft_format_reward_func(completions, **kwargs) -> list[float]:
    pattern = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    responses = [completion["content"] for completion in completions]
    matches = [re.search(pattern, r, flags=re.DOTALL) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def count_xml(text) -> float:
    count = 0.0
    if text.count("<reasoning>\n") == 1:
        count += 0.125
    if text.count("\n</reasoning>\n") == 1:
        count += 0.125
    if text.count("\n<answer>\n") == 1:
        count += 0.125
        count -= len(text.split("\n</answer>\n")[-1]) * 0.001
    if text.count("\n</answer>") == 1:
        count += 0.125
        count -= (len(text.split("\n</answer>")[-1]) - 1) * 0.001
    return count

def xmlcount_reward_func(completions, **kwargs) -> list[float]:
    contents = [completion["content"] for completion in completions]
    return [count_xml(c) for c in contents]

# %% [markdown]
# 4) GRPO Trainer configuration and training

# %%
max_prompt_length = 256
training_args = GRPOConfig(
    learning_rate=5e-6,
    adam_beta1=0.9,
    adam_beta2=0.99,
    weight_decay=0.1,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",
    logging_steps=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,   # try 4 for smoother training if GPU allows
    num_generations=6,               # reduce if OOM
    max_prompt_length=max_prompt_length,
    max_completion_length=max_seq_length - max_prompt_length,
    max_steps=250,                   # increase for better results
    save_steps=250,
    max_grad_norm=0.1,
    report_to="none",
    output_dir="outputs",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[
        xmlcount_reward_func,
        soft_format_reward_func,
        strict_format_reward_func,
        int_reward_func,
        correctness_reward_func,
    ],
    args=training_args,
    train_dataset=dataset,
)

# Start training (expect improvements after ~150–200 steps per course guidance)
trainer.train()

# %% [markdown]
# 5) Save LoRA adapters and quick test generation

# %%
# Save LoRA adapters
model.save_lora("grpo_saved_lora")

# Test the model on a simple prompt
from vllm import SamplingParams

test_text = tokenizer.apply_chat_template(
    [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Calculate pi."},
    ],
    tokenize=False,
    add_generation_prompt=True,
)

sampling_params = SamplingParams(
    temperature=0.8,
    top_p=0.95,
    max_tokens=512,
)

out = (
    model.fast_generate(
        test_text,
        sampling_params=sampling_params,
        lora_request=model.load_lora("grpo_saved_lora"),
    )
    .outputs
    .text
)
print("=== Model Output ===\n", out)

# %% [markdown]
# 6) Save merged model variants and optional push to Hugging Face Hub
# - Merged 16-bit often yields best quality for sharing or further use.

# %%
# Save merged 16-bit locally
model.save_pretrained_merged("model", tokenizer, save_method="merged_16bit")

# Optional: Push to Hugging Face Hub
# 1) Create a write token at https://huggingface.co/settings/tokens
# 2) Uncomment and fill in your repo path and token:
# HF_TOKEN = "hf_xxx"
# HUB_REPO = "your-username/model-name"
# model.push_to_hub_merged(HUB_REPO, tokenizer, save_method="merged_16bit", token=HF_TOKEN)

# Optional: Push GGUF quantized model variants for llama.cpp or Jan/OpenWebUI
# model.push_to_hub_gguf(
#     HUB_REPO,
#     tokenizer,
#     quantization_method=["q4_k_m", "q8_0", "q5_k_m"],
#     token=HF_TOKEN,
# )

print("All done.")
