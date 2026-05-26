# Travel Chatbot — Fine-Tuned Mistral-7B with LoRA

Fine-tuned a 7-billion parameter LLM to act as a domain-specific travel assistant, using parameter-efficient fine-tuning (PEFT) techniques to train on consumer-grade GPU budgets.

## What This Project Demonstrates

| Skill Area | Details |
|---|---|
| LLM Fine-Tuning | Supervised fine-tuning of Mistral-7B-Instruct using LoRA adapters |
| Parameter-Efficient Training | QLoRA: 4-bit quantization + LoRA reduces trainable params to 0.58% of total |
| Data Engineering | Curated and filtered 7,248 samples from a 44,734-sample HuggingFace dataset |
| ML Pipeline Design | End-to-end: data prep → model config → training → evaluation → artifact packaging |
| NLP & Prompt Engineering | Mistral instruction-tuning format, tokenizer configuration, inference pipeline |

## Tech Stack

- **Model**: `mistralai/Mistral-7B-Instruct-v0.2`
- **Fine-tuning**: PEFT / LoRA (`peft`, `trl` SFTTrainer)
- **Quantization**: BitsAndBytes 4-bit QLoRA (NF4, double quantization, bfloat16)
- **Data**: HuggingFace `datasets` — `soniawmeyer/travel-conversations-finetuning`
- **Training**: Hugging Face `transformers`, `TrainingArguments`, cosine LR scheduler
- **Hardware**: NVIDIA A100-SXM4-40GB (Google Colab)
- **Visualization**: Matplotlib (train vs. validation loss curves)

## Approach

### 1. Dataset Curation
The raw dataset contained 44,734 multi-turn travel conversations across diverse topics. I filtered to 36 high-quality travel-domain topics (flights, hotels, itinerary planning, visas, transport) — retaining **7,248 relevant samples**.

### 2. Data Formatting
Formatted each multi-turn conversation into Mistral's instruction template:
```
<s>[INST] user turn [/INST] assistant turn </s>
<s>[INST] user turn [/INST] assistant turn </s>
```
Split 90/10 into train (6,523) and eval (725) sets.

### 3. QLoRA Setup
Loaded the base model in **4-bit NF4 quantization** to reduce VRAM usage from ~28 GB to ~6 GB. Applied LoRA adapters to all attention and MLP projection layers:
- `r=16`, `lora_alpha=32`, `dropout=0.05`
- Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **41.9M trainable parameters** out of 7.28B total (0.58%)

### 4. Training
- 3 epochs, batch size 8, gradient accumulation 4 (effective batch = 32)
- Learning rate: `2e-4` with cosine decay and 20 warmup steps
- Final training loss: **0.736**
- Runtime: ~2.6 hours on A100

### 5. Artifact
The trained LoRA adapter is saved separately from the base model (~168 MB zipped), enabling lightweight deployment — load the adapter on top of any Mistral-7B base at inference time.

## Results

The fine-tuned model answers travel queries (trip planning, visa requirements, hotel recommendations, itinerary suggestions) with structured, domain-appropriate responses.

**Example inference:**
```
User: Can you help me plan an itinerary for Rome in 3 days?

Bot: Day 1: Colosseum → Roman Forum → Palatine Hill → Pantheon
     Day 2: Vatican Museums → St. Peter's Square → Sistine Chapel → Trevi Fountain
     Day 3: Spanish Steps → ...
```

## Project Structure

```
travel-bot-finetune-lora/
├── src/
│   └── Finetune_Travel_Chatbot.ipynb   # Full training notebook
├── artifacts/
│   └── mistral-travel-finetuned-adapter.zip  # Trained LoRA adapter
└── docs/
    └── learning.md                     # Concept notes and review
```
