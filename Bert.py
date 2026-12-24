import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

MODEL_NAME = "bert-base-uncased"
TRAIN_SIZE = 2000      # raise to 25000 for the full training set (much slower)
TEST_SIZE = 500
MAX_LENGTH = 256
OUTPUT_DIR = "./bert-imdb-sentiment"

# 1. Load the dataset (labels: 0 = negative, 1 = positive)
#dataset = load_dataset("imdb")
dataset = load_dataset("stanfordnlp/imdb")
train_ds = dataset["train"].shuffle(seed=42).select(range(TRAIN_SIZE))
test_ds = dataset["test"].shuffle(seed=42).select(range(TEST_SIZE))

# 2. Tokenize the text
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)


train_ds = train_ds.map(tokenize, batched=True)
test_ds = test_ds.map(tokenize, batched=True)

# 3. Load BERT with a 2-class classification head
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "NEGATIVE", 1: "POSITIVE"},
    label2id={"NEGATIVE": 0, "POSITIVE": 1},
)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds)}


# 4. Train
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=25,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)

trainer.train()
print("Final evaluation:", trainer.evaluate())

# 5. Save the model and tokenizer
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# 6. Try it on new sentences
classifier = pipeline("sentiment-analysis", model=OUTPUT_DIR, tokenizer=OUTPUT_DIR)
samples = [
    "This movie was absolutely wonderful, I loved every minute!",
    "A boring, predictable plot and terrible acting.",
    "Its a Bomber",
]
for text, result in zip(samples, classifier(samples)):
    print(f"{result['label']:8} ({result['score']:.2f})  {text}")