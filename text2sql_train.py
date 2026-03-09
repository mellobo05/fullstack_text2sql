import json
import requests 
import torch 

from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import TrainingArguments, Trainer, pipeline
from peft import LoraConfig, get_peft_model
import faiss
from sentence_transformers import SentenceTransformer

#1. Download Dataset Automatically 

DATA_URL = "https://fsl-assessment-public-files.s3.us-east-1.amazonaws.com/ai-challenge/genai_engineer_challenge_dataset.json"
DATA_file = "dataset.json"

print("Downloading dataset")

response = requests.get(DATA_URL)

with open(DATA_file, "wb") as f:
    f.write(response.content)

print("Dataset saved locally")

#2. Load dataset
print("Loading dataset")

with open(DATA_file, "r") as f:
    data = json.load(f)

print("Total examples", len(data))

formatted_data = []

for row in data:

    prompt = f"""
    schema : {row['context']}

    Question: {row['question']}

    Generate SQL:
    """
    formatted_data.append({
        "text": prompt + row["answer"],
        "prompt" : prompt,
        "answer" : row["answer"],
        "context": row["context"],
        "question": row["question"],
    })

dataset = Dataset.from_list(formatted_data)
test_prompt = formatted_data[0]["prompt"]

print("Building FAISS index for retrieval")
retrieval_texts = [
    f"{row['context']} {row['question']}" for row in data
]
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
embs = embedding_model.encode(retrieval_texts, convert_to_numpy=True, show_progress_bar=True).astype("float32")
dim = embs.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embs)

#4. load Base Model
model_name = "Salesforce/codegen-350M-mono"

print("Loading model")

tokenizer = AutoTokenizer.from_pretrained(model_name)

tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype= torch.float16 if torch.cuda.is_available() else torch.float32
)
model.config.pad_token_id = tokenizer.pad_token_id

#5 Tokenize the dataset 
def tokenize(batch):
    tok = tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=256,
    )
    tok["labels"] = tok["input_ids"].copy()
    return tok

tokenized_dataset = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

#6. Base model evaluation 
print("\nBaseline Model Output\n")

generator = pipeline(
    "text-generation",
    model = model,
    tokenizer = tokenizer
)

baseline_output = generator(test_prompt, max_length=120)[0]["generated_text"]

print(baseline_output)

#7. Applying PEFT - LORA 
print("\n Applying LORA adapters")

config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["qkv_proj", "out_proj"],
    lora_dropout = 0.05,
    bias = "none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, config)
model.print_trainable_parameters()

#8. Training Setup
training_args = TrainingArguments(
    output_dir="./sql_model",
    per_device_train_batch_size = 8,
    num_train_epochs = 3,
    logging_steps = 10,
    save_strategy="epoch",
    torch_compile=True, 
    fp16=torch.cuda.is_available()
)

trainer = Trainer(
    model = model,
    args = training_args,
    train_dataset = tokenized_dataset
)

#9 Train Model
print("\n Training starts")

trainer.train()

trainer.save_model("sql_finetuned")
tokenizer.save_pretrained("sql_finetuned")

print("Model saved")

#10. Evaluate Fine tune model

print("\n Fine Tune Lora model Output\n")

generator = pipeline(
    "text-generation",
    model=trainer.model,
    tokenizer=tokenizer
)

output = generator(test_prompt, max_length=120)[0]["generated_text"]

print(output)