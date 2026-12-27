# train_detector_x.py — QLoRA для детектора (Qwen2.5-7B-Instruct, 4-bit)
# Параметры как в статье: r=64, alpha=16, dropout=0.05, epochs=2, eff_batch=8.
# Правки: bf16, adamw_8bit, без gradient_checkpointing, save_steps=50,
# save_only_model=False, torch_empty_cache_steps убран.

import os
os.environ["USE_HUB_KERNELS"] = "0"

import json, time, torch
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, TrainingArguments, Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

BASE = Path(r"C:\Users\alena\HSE\LoRA_experiment")
MODEL_PATH = BASE / "models" / "Qwen2.5-7B-Instruct"
DATA_PATH = BASE / "data" / "dataset_detector.json"
OUT_DIR = BASE / "models" / "detector_lora"

MAX_LEN = 512          # не трогаем — эксперимент идентичен zero-shot
LORA_R = 64
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
EPOCHS = 2
BATCH_SIZE = 1
GRAD_ACCUM = 8
LR = 2e-4

# --- 1. Данные ---
data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
train_raw, val_raw = data["train"], data["val"]
print(f"train={len(train_raw)}, val={len(val_raw)}")

def to_text(ex):
    return (
        f"<|im_start|>user\n{ex['instruction']}<|im_end|>\n"
        f"<|im_start|>assistant\n{ex['output']}<|im_end|>"
    )

train_ds = Dataset.from_list([{"text": to_text(ex)} for ex in train_raw])
val_ds = Dataset.from_list([{"text": to_text(ex)} for ex in val_raw])

# --- 2. Токенизатор ---
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

def tokenize(batch):
    enc = tokenizer(batch["text"], truncation=True, max_length=MAX_LEN, padding=False)
    enc["labels"] = enc["input_ids"].copy()
    return enc

train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
val_ds = val_ds.map(tokenize, batched=True, remove_columns=["text"])

# --- 3. Модель 4-bit (bf16) ---
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    str(MODEL_PATH),
    quantization_config=bnb,
    device_map="auto",
    trust_remote_code=True,
)
# gradient_checkpointing отключён (use_gradient_checkpointing=False)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

# --- 4. LoRA ---
lora = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

# --- 5. Обучение ---
args = TrainingArguments(
    output_dir=str(OUT_DIR),
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    bf16=True,
    fp16=False,
    optim="adamw_8bit",
    dataloader_num_workers=0,
    logging_steps=20,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=3,
    save_only_model=False,      # полный resume (optimizer + state)
    eval_strategy="steps",
    eval_steps=200,
    report_to="none",
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding=True),
)

t0 = time.time()
trainer.train()
print(f"Обучение завершено за {(time.time()-t0)/60:.1f} мин")

# --- 6. Сохранить адаптер ---
OUT_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(OUT_DIR))
tokenizer.save_pretrained(str(OUT_DIR))
print(f"Сохранено: {OUT_DIR}")