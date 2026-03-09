## Text2SQL Training Script

This project fine-tunes a small code-generation language model for **text-to-SQL** using a public JSON dataset, and builds a **FAISS** index for fast retrieval over the training examples.

### Project Structure

- **`text2sql_train.py`**: End-to-end script that:
  - Downloads the JSON dataset.
  - Formats each row into a prompt/answer pair.
  - Builds a Hugging Face `Dataset`.
  - Creates a FAISS index over `(context + question)` using sentence embeddings.
  - Loads `Salesforce/codegen-350M-mono` as a base model.
  - Applies LoRA (PEFT) for efficient fine-tuning.
  - Trains the model and saves it to `sql_finetuned/`.
  - Runs baseline and fine-tuned generations for comparison.
- **`requirements.txt`**: Python dependencies.

### Requirements

- Python 3.10+ (Windows)
- (Recommended) NVIDIA GPU with CUDA for faster training.

Install dependencies from the project root:

```bash
pip install -r requirements.txt
```

### How It Works

1. **Dataset download**
   - Downloads `genai_engineer_challenge_dataset.json` from a public S3 URL to `dataset.json`.

2. **Prompt formatting**
   - For each row, builds a text example:
     - Includes `schema` (from `context`) and `Question`.
     - Appends the ground-truth SQL `answer`.
   - Stores `text`, `prompt`, `answer`, `context`, `question` in a list and converts it to a Hugging Face `Dataset`.

3. **FAISS retrieval index**
   - Uses `SentenceTransformer("all-MiniLM-L6-v2")` to embed `context + question`.
   - Stores embeddings in a FAISS `IndexFlatL2` for fast similarity search.
   - You can call `index.search(...)` with a new embedded question to retrieve similar examples.

4. **Model & tokenizer**
   - Loads `Salesforce/codegen-350M-mono` via `AutoModelForCausalLM` and `AutoTokenizer`.
   - Sets `pad_token` to `eos_token` and aligns `pad_token_id` in the model config.

5. **Tokenization for training**
   - Tokenizes `example["text"]` with fixed `max_length` and padding.
   - Creates a `tokenized_dataset` with `input_ids`, `attention_mask`, and `labels` (copy of `input_ids`).
   - Drops original text columns so `Trainer` receives only tensors.

6. **LoRA fine-tuning**
   - Uses `peft.LoraConfig` to add LoRA adapters to attention modules (`qkv_proj`, `out_proj`).
   - Trains using Hugging Face `Trainer` with `TrainingArguments` (batch size, epochs, logging, fp16 if GPU).
   - Saves the adapter-augmented model and tokenizer to `sql_finetuned/`.

7. **Evaluation**
   - Generates a baseline SQL output with the base model.
   - Generates a second output with the fine-tuned (LoRA) model for comparison.

### Running the Script

From the project root:

```bash
python text2sql_train.py
```

The script will:

1. Download the dataset.
2. Build the prompts and FAISS index.
3. Load the model/tokenizer.
4. Run a baseline generation.
5. Fine-tune with LoRA.
6. Save the fine-tuned model to `sql_finetuned/`.
7. Generate SQL using the fine-tuned model.

### Using the FAISS Index (Example)

Inside a Python session with the script’s variables loaded:

```python
def retrieve_similar_examples(question, k=5):
    query_emb = embedding_model.encode([question], convert_to_numpy=True).astype("float32")
    D, I = index.search(query_emb, k)
    return [data[i] for i in I[0]]
```

You can then use `retrieve_similar_examples()` to fetch the most relevant rows and build a richer RAG-style prompt for inference.

### Notes & Tips

- To speed up training:
  - Reduce `max_length` in tokenization (e.g., 512 → 256).
  - Increase `per_device_train_batch_size` if GPU memory allows.
  - Use `fp16` (already enabled when `torch.cuda.is_available()` is `True`).
- If you run on CPU only, expect training to be slow; consider using a GPU-enabled environment.

