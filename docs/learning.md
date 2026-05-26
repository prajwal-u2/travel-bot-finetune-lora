# Travel Chatbot Fine-Tuning — Notes

---

## The Approach: SFT on a Domain Dataset

Took Mistral-7B-Instruct-v0.2 (pre-trained on general internet text) and continued training it on travel-specific conversations. The goal was to shift the model's default behavior toward travel domain responses — better tone, better topic coverage, more relevant answers — without training from scratch.

SFT (Supervised Fine-Tuning) means the model is shown input-output pairs and trained to reproduce the outputs. Here: (user travel question → assistant answer). The model already knows how to generate coherent text; SFT teaches it *what kind* of text to generate in this context.

---

## LoRA — Why and How

Full fine-tuning on a 7B model means updating 7 billion parameters, storing their gradients, and running a full optimizer state. That's prohibitively expensive for a small domain dataset and risks overwriting the general capabilities the model already has (catastrophic forgetting).

LoRA instead freezes the original weights entirely and injects small trainable matrices alongside specific layers. For a weight matrix `W` (shape `d × k`), LoRA adds:

```
output = Wx + BAx
```

Where `B` is `d × r` and `A` is `r × k`, with `r` (the rank) much smaller than `d` or `k`. The update `BA` is low-rank — it can only express a limited set of transformations, which acts as a regularizer and keeps parameter count tiny.

In this project: **41.9M trainable params out of 7.28B total (0.58%)**.

### Config

```python
LoraConfig(
    r=16,
    lora_alpha=32,       # scales adapter output by alpha/r = 2.0
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
```

Targeting all attention projections (Q, K, V, O) and all FFN projections. Attention layers control what the model focuses on; FFN layers store factual associations. Applying LoRA to both gives the adapter maximum coverage.

`lora_alpha / r` is the scale factor applied to the adapter's output before it gets added to the base layer. Here `32/16 = 2.0` — the adapter's contribution is doubled. Higher alpha gives the adapter more influence over the output.

Since base weights are frozen, catastrophic forgetting doesn't happen — the adapter adds domain knowledge on top without touching what was already learned.

---

## QLoRA — Fitting a 7B Model in Training VRAM

Mistral-7B in fp16 is ~14.6 GB just to load. Add activations, gradients, and optimizer states during training and you blow past 40 GB easily.

QLoRA stores the frozen base model weights in **4-bit** instead of 16-bit. The LoRA adapter stays in bf16. VRAM footprint drops from ~14.6 GB to ~3.6 GB for the base weights.

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)
```

At runtime, each layer's 4-bit weights are dequantized to bf16 on the fly for the actual computation, then discarded. Only adapter gradients flow through backprop — no gradients are needed for the frozen base, so they're never stored.

**NF4 (NormalFloat4)**: Neural network weights follow a roughly normal distribution — most values are near zero. NF4 places more quantization bins near zero and fewer at the extremes, so it represents typical weight values more accurately than uniform INT4.

**Double quantization**: The scale constants used to map 4-bit values back to float are themselves quantized, saving an extra ~0.4 bits per parameter.

**`prepare_model_for_kbit_training`**: Casts layernorm layers to fp32 (more numerically stable), enables gradient checkpointing, and puts the output embedding in fp32. Necessary for backprop to work correctly through a quantized model.

**Gradient checkpointing**: Instead of keeping all forward-pass activations in memory for backprop, only checkpoint layers are saved — the rest are recomputed during the backward pass. Trades ~30% more compute for significantly less activation memory.

---

## Dataset Curation

Source: `soniawmeyer/travel-conversations-finetuning` (HuggingFace), 44,734 multi-turn conversations.

The dataset was pre-labeled with BERT topic modeling. Topics like `"54_airline_travel_delta_loyalty"` or `"3_moscow_poland_petersburg_gdańsk"` made it easy to slice. Hand-selected 36 topic clusters across flights, hotels, trip planning, and transport — retaining 7,248 samples. Training on off-topic data dilutes the signal; focused data is worth more per sample.

Split 90/10 → 6,523 train / 725 eval.

### Mistral's instruction format

```
<s>[INST] user message [/INST] assistant response </s>
<s>[INST] next user message [/INST] next response </s>
```

Mistral was pre-trained with this exact template, so the model already associates `[INST]...[/INST]` with instruction-following. Fine-tuning with the same format means the model immediately understands the task structure. Each conversation was parsed turn-by-turn and assembled into this format before training.

---

## Training Config

```python
TrainingArguments(
    num_train_epochs=3,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,   # effective batch = 32
    learning_rate=2e-4,
    bf16=True,
    warmup_steps=20,
    lr_scheduler_type="cosine",
    eval_strategy="epoch",
    load_best_model_at_end=True,
)
```

**Gradient accumulation**: Gradients from 4 forward passes are summed before the optimizer steps. Equivalent to batch size 32 without the VRAM cost.

**Cosine LR schedule**: Warms up to `2e-4` over 20 steps, then decays smoothly to near zero. Smoother than step decay — avoids abrupt changes when the model is already close to converged.

**bf16 over fp16**: bfloat16 has the same exponent range as fp32 (8 bits) with reduced mantissa precision (7 bits). fp16 has a much narrower range (5-bit exponent), making it prone to overflow/underflow during training. A100s have native bf16 support.

**SFTTrainer** (from `trl`) wraps HuggingFace `Trainer` with SFT-specific conveniences: sequence packing, dataset validation, and clean PEFT integration.

---

## Results

- Final training loss: **0.736**
- Runtime: **~2.6 hours on A100 (40 GB)**
- Steps: 612 over 3 epochs

Cross-entropy loss is the model's average surprise per token — lower means it's more confident about the next token in travel conversations. Train and eval loss were plotted across epochs; both decreased steadily with no divergence, indicating healthy convergence without overfitting.

The adapter was saved separately from the base model (`trainer.model.save_pretrained()`), tokenizer alongside it, then zipped. The adapter directory is self-contained — it includes the tokenizer config and chat template, so anyone with the base model can load and run it.

---

## Inference

```python
base_model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config, ...)
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()
```

The adapter sits on top of the base model — load order matters. Separating them means the adapter (~168 MB) can be versioned and distributed independently of the 14 GB base.

**Generation:**
```python
model.generate(max_new_tokens=300, temperature=0.7, top_p=0.9, do_sample=True)
```

Temperature rescales logits before softmax. Below 1.0 sharpens the distribution (model favors high-probability tokens — more deterministic). Above 1.0 flattens it (more random). At 0.7, outputs are coherent without being repetitive.

Top-p (nucleus sampling) keeps only the smallest set of tokens whose cumulative probability reaches `p=0.9`, then samples from that subset. Prevents sampling very unlikely (incoherent) tokens while preserving diversity. Better than top-k for variable-length distributions.

---

## What Could Be Improved

**Rank**: `r=16` was a safe starting point. Increasing to 32 or 64 gives the adapter more capacity but risks overfitting on a 7K sample dataset. Worth experimenting with more data.

**DPO after SFT**: SFT teaches imitation — the model learns to sound like the training data. DPO (Direct Preference Optimization) adds a preference alignment stage where the model learns to prefer better responses over worse ones. A natural next step if output quality needs tuning.

**RAG for factual queries**: Visa rules, entry requirements, airline policies change frequently. Baking facts into model weights during fine-tuning means they go stale. A retrieval layer over an up-to-date document store would be more reliable for those query types.

**Evaluation beyond loss**: BLEU/ROUGE against reference answers, human ratings on coherence and relevance, head-to-head comparison against the base Mistral model on a travel-specific test set. Loss tells you the model is learning; it doesn't tell you if the answers are actually good.

---

## Libraries

| Library | Role |
|---|---|
| `transformers` | Base model, tokenizer, TrainingArguments |
| `peft` | LoRA config, `get_peft_model`, `PeftModel`, `prepare_model_for_kbit_training` |
| `trl` | SFTTrainer |
| `bitsandbytes` | 4-bit quantization |
| `accelerate` | `device_map="auto"` — spreads model layers across available devices |
| `datasets` | Dataset loading, filtering, mapping, splitting |
