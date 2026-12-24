# https://huggingface.co/datasets/SetFit/emotion

from datasets import load_dataset
dataset = load_dataset("SetFit/emotion")

train_data = dataset["train"]
test_data = dataset["test"]

print ("train_data.shape ",train_data.shape)

print ("train_data[3] ",train_data[3])

print ("test_data.shape", test_data.shape)

print ("test_data[0] ", test_data[0])

from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Tokenization function
def tokenize_function(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True)

# Apply tokenization
train_dataset = train_data.map(tokenize_function, batched=True)
test_dataset = test_data.map(tokenize_function, batched=True)

# Convert to PyTorch format
train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
test_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])


from transformers import AutoModelForSequenceClassification

# Load BERT model (6 output classes)
base_model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=6)

print(base_model)

# https://huggingface.co/docs/peft/v0.8.0/en/package_reference/lora

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType

# Define LoRA Configuration
lora_config = LoraConfig(
    r=8,  # Low-rank adaptation dimension
    lora_alpha=32,  # Scaling factor
    lora_dropout=0.05,  # Dropout rate
    target_modules=["query", "value"]  # Apply LoRA to self-attention layers only
)

# Prepare model for LoRA
base_model = prepare_model_for_kbit_training(base_model)

# Convert model into LoRA-enabled model
peft_model = get_peft_model(base_model, lora_config)

# Print trainable parameters
peft_model.print_trainable_parameters()

# https://huggingface.co/docs/transformers/en/trainer

from transformers import TrainingArguments, Trainer

training_args = TrainingArguments( # configuration class that defines how training should happen
    output_dir="./model_checkpoints",  # Where to save model
    num_train_epochs=1,  # Train for 1 epoch
    per_device_train_batch_size=16,  # 16 samples per GPU/CPU
    eval_strategy="epoch",  # Evaluate after every epoch
    save_strategy="epoch",  # Save model after each epoch
    logging_steps=10,  # Log training metrics every 10 steps
    load_best_model_at_end=True,  # Automatically load best checkpoint
    fp16=True  # Use mixed precision for faster training (if GPU supports it)
)

# A high-level class that automates training, evaluation, and saving models.
# It wraps around your model and dataset, handling:

# Training loops.
# Evaluation during training.
# Model saving & checkpointing.

trainer = Trainer(
    model=peft_model,  # LoRA fine-tuned model
    args=training_args,  # Training settings
    train_dataset=train_dataset,  # Training data
    eval_dataset=test_dataset,  # Test data
    #tokenizer=tokenizer  # Tokenizer for processing text,
    processing_class=tokenizer,      # was: tokenizer=tokenizer
)

trainer.train()

# inference
from transformers import pipeline, AutoModelForSequenceClassification
from peft import PeftModel

# Load the finetuned model
#         0: "joy",
#         1: "anger",
#         2: "sadness",
#         3: "fear",
#         4: "surprise",
#         5: "neutral"

finetuned_model = AutoModelForSequenceClassification.from_pretrained("./model_checkpoints/checkpoint-1000", num_labels=6)

emotion_classifier = pipeline("text-classification", model=finetuned_model, tokenizer="bert-base-uncased")

# Test on new sentences
print(emotion_classifier("I am so happy today!"))
print(emotion_classifier("I feel terrible and sad."))

from transformers import BitsAndBytesConfig
import torch
from transformers import AutoModelForSequenceClassification
from peft import get_peft_model


# Apply 4-bit quantization to reduce memory
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,  # Enable 4-bit quantization
    bnb_4bit_compute_dtype=torch.float16,  # Compute in float16
    bnb_4bit_use_double_quant=True,  # Double quantization for efficiency
)

# Load quantized BERT model
base_model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=6,
    quantization_config=bnb_config
)

peft_model = get_peft_model(base_model, lora_config)

from transformers import pipeline

# Load fine-tuned model from HF Hub
emotion_classifier = pipeline("text-classification", model="your-hf-username/bert-emotion-lora")

# Test on new sentences
print(emotion_classifier("I am so happy today!"))
print(emotion_classifier("I feel terrible and sad."))






