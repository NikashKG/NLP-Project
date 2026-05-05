# ==============================
# 1. Load Dataset
# ==============================
from datasets import load_dataset

dataset = load_dataset("squad", split="train")


# ==============================
# 2. Preprocess
# ==============================
def preprocess(example):
    return {
        "input_text": "generate question: " + example["context"],
        "target_text": example["question"]
    }

dataset = dataset.map(preprocess)


# ==============================
# 3. Load Model & Tokenizer
# ==============================
from transformers import T5Tokenizer, T5ForConditionalGeneration

tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("t5-small")


# ==============================
# 4. Tokenization
# ==============================
def tokenize(example):
    inputs = tokenizer(
        example["input_text"],
        truncation=True,
        padding="max_length",
        max_length=256   # ⚡ reduced for speed
    )

    targets = tokenizer(
        example["target_text"],
        truncation=True,
        padding="max_length",
        max_length=64
    )

    inputs["labels"] = targets["input_ids"]
    return inputs


dataset = dataset.map(tokenize, batched=True)

# Remove unused columns (avoids trainer issues)
dataset = dataset.remove_columns([
    col for col in dataset.column_names
    if col not in ["input_ids", "attention_mask", "labels"]
])


# ==============================
# 5. Training Setup
# ==============================
from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=4,
    num_train_epochs=1,
    logging_steps=100,
    save_steps=500,

    # ⚡ GPU optimization
    fp16=True,                # faster on GPU
    report_to="none",         # avoids warnings/logging issues
)


# ==============================
# 6. Trainer
# ==============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)


# ==============================
# 7. Train
# ==============================
trainer.train()


# ==============================
# 8. Save Model
# ==============================
model.save_pretrained("qg_model")
tokenizer.save_pretrained("qg_model")