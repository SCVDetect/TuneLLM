# #!/usr/bin/env python3
# # train_and_eval_llama.py
# import os
# import json
# import glob
# import torch
# import shutil
# import pandas as pd
# from datasets import Dataset
# from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, matthews_corrcoef
# from unsloth import FastLanguageModel
# from transformers import TrainingArguments
# from trl import SFTTrainer

# torch.cuda.empty_cache()

# # -------------------------
# # CONFIG / PATHS
# # -------------------------
# dpath = "/home/rz.lekeufack/Rosmael/Imbaldata/JLineVD/ProjectKB/JGNNdet/sourcescripts/storage/cache/Dataset"
# csv_file = os.path.join(dpath, "Dataset_metadata.csv")
# output_dir = "./llama_java_vul_finetuned"

# # -------------------------
# # LOAD & PREPARE DATA
# # -------------------------
# df = pd.read_csv(csv_file)
# keepcol = ['id', 'CWE-ID', 'func_before', 'vul', 'label']
# df = df[keepcol].dropna(subset=['func_before'])

# # sample subset (adjust nsample as needed)
# nsample = 100
# vuldf = df[df['vul'] == 1] #.sample(nsample // 2, random_state=42)
# nonvuldf = df[df['vul'] == 0]#.sample(nsample // 2, random_state=42)
# df = pd.concat([vuldf, nonvuldf], ignore_index=True).reset_index(drop=True)

# # split by provided label column (expects 'train'/'test')
# train_df = df[df['label'] == 'train'].reset_index(drop=True)
# test_df = df[df['label'] == 'test'].reset_index(drop=True)

# print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")

# # -------------------------
# # FORMAT DATA FOR TRAINING
# # -------------------------
# def format_java_vulnerability_data(records):
#     formatted = []
#     for record in records:
#         code = record['func_before']
#         is_vul = int(record['vul'])
#         cwe_id = str(record.get('CWE-ID', 'None'))
#         rec_id = record.get('id', 'Unknown')
#         if is_vul == 1:
#             label = f"VULNERABLE (CWE-{cwe_id})"
#         else:
#             label = "SAFE (No vulnerability detected)"
#         prompt = (
#             "<|start_header_id|>user<|end_header_id|>\n"
#             "Analyze the following Java method for security vulnerabilities.\n"
#             "If it is vulnerable, identify the CWE category. Otherwise, respond 'SAFE'.\n\n"
#             f"```java\n{code}\n```\n"
#             "<|start_header_id|>assistant<|end_header_id|>\n"
#             f"{label}"
#         )
#         formatted.append({
#             "text": prompt,
#             "id": rec_id,
#             "cwe": cwe_id if is_vul == 1 else None,
#             "vulnerable": is_vul
#         })
#     return formatted

# train_data = format_java_vulnerability_data(train_df.to_dict('records'))
# test_data = format_java_vulnerability_data(test_df.to_dict('records'))

# print(f"Formatted {len(train_data)} training and {len(test_data)} testing samples.")

# train_dataset = Dataset.from_list(train_data)
# test_dataset = Dataset.from_list(test_data)

# # -------------------------
# # MODEL SETUP
# # -------------------------
# # NOTE: adjust the model_name to the checkpoint you want to use
# base_model_name = "unsloth/llama-3-8b-bnb-4bit"

# model, tokenizer = FastLanguageModel.from_pretrained(
#     model_name=base_model_name,
#     max_seq_length=4096,
#     dtype=None,
#     load_in_4bit=True,
# )

# model = FastLanguageModel.get_peft_model(
#     model,
#     r=32,
#     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
#     lora_alpha=32,
#     lora_dropout=0.1,
#     bias="none",
#     use_gradient_checkpointing=True,
#     random_state=3407,
# )

# # -------------------------
# # TRAINING ARGS & TRAINER
# # -------------------------
# training_args = TrainingArguments(
#     output_dir=output_dir,
#     per_device_train_batch_size=2,
#     gradient_accumulation_steps=4,
#     warmup_steps=20,
#     max_steps=100,
#     learning_rate=1e-4,
#     fp16=not torch.cuda.is_bf16_supported(),
#     bf16=torch.cuda.is_bf16_supported(),
#     logging_steps=10,
#     optim="adamw_8bit",
#     weight_decay=0.01,
#     lr_scheduler_type="cosine",
#     seed=3407,
#     report_to=None,
#     save_steps=50,
#     save_total_limit=2,
# )

# trainer = SFTTrainer(
#     model=model,
#     tokenizer=tokenizer,
#     train_dataset=train_dataset,
#     eval_dataset=test_dataset,
#     dataset_text_field="text",
#     max_seq_length=4096,
#     args=training_args,
#     packing=False,
# )

# # -------------------------
# # HELPERS: check for a valid trained model
# # -------------------------
# def trained_model_exists(path):
#     """Return True if the output dir contains model checkpoint files (supports sharded/safetensors)."""
#     if not os.path.isdir(path):
#         return False
#     # look for common file patterns used by transformers/PEFT
#     patterns = [
#         "pytorch_model.bin", "pytorch_model-*.bin", "adapter_model.bin",
#         "model.safetensors", "*.safetensors", "pytorch_model.bin.index.json",
#         "pytorch_shard-*.bin"
#     ]
#     for pat in patterns:
#         matches = glob.glob(os.path.join(path, pat))
#         if matches:
#             return True
#     # also check for adapter folder or tokenizer files as a weaker signal
#     if os.path.exists(os.path.join(path, "adapter_model.bin")):
#         return True
#     return False

# # -------------------------
# # TRAIN or LOAD
# # -------------------------
# if not trained_model_exists(output_dir):
#     print("No existing trained model found — starting fine-tuning...")
#     trainer.train()
#     os.makedirs(output_dir, exist_ok=True)
#     # save model + tokenizer (FastLanguageModel / PEFT should handle adapters)
#     print("Saving model and tokenizer...")
#     model.save_pretrained(output_dir)
#     tokenizer.save_pretrained(output_dir)
#     # write a small metadata file to help future loads
#     meta = {
#         "base_model": base_model_name,
#         "peft": True,
#         "max_seq_length": 4096,
#         "load_in_4bit": True
#     }
#     with open(os.path.join(output_dir, "save_metadata.json"), "w") as fh:
#         json.dump(meta, fh, indent=2)
#     print(f"Model saved to {output_dir}")
# else:
#     print("Existing fine-tuned model found — skipping training and loading model from disk.")
#     # load weights into existing model object (or reinstantiate)
#     # we will reload robustly below

# # -------------------------
# # ROBUST LOADER: try GPU offload -> no-quantize -> cpu
# # -------------------------
# def load_trained_model_robust(model_path):
#     """Try to load with device_map='auto' + CPU offload, else fallback to CPU-only."""
#     # First attempt: prefer 4-bit + offload if possible
#     try:
#         print("Attempting to load model with device_map='auto' and CPU offload (4-bit)...")
#         m, t = FastLanguageModel.from_pretrained(
#             model_name=model_path,
#             max_seq_length=4096,
#             dtype=None,
#             load_in_4bit=True,
#             device_map="auto",
#             llm_int8_enable_fp32_cpu_offload=True,
#             low_cpu_mem_usage=True,
#         )
#         print("Loaded (4-bit + offload).")
#         return m, t
#     except Exception as e:
#         print("First load attempt failed:", repr(e))

#     # Second attempt: try loading without 4-bit quantization but with device_map auto
#     try:
#         print("Attempting to load model without 4-bit quantization (device_map='auto')...")
#         m, t = FastLanguageModel.from_pretrained(
#             model_name=model_path,
#             max_seq_length=4096,
#             dtype=None,
#             load_in_4bit=False,
#             device_map="auto",
#             low_cpu_mem_usage=True,
#         )
#         print("Loaded (no 4-bit).")
#         return m, t
#     except Exception as e:
#         print("Second load attempt failed:", repr(e))

#     # Final fallback: load everything on CPU
#     print("Falling back to loading model on CPU (safe fallback).")
#     m, t = FastLanguageModel.from_pretrained(
#         model_name=model_path,
#         max_seq_length=4096,
#         dtype=None,
#         load_in_4bit=False,
#         device_map={"": "cpu"},
#         low_cpu_mem_usage=True,
#     )
#     return m, t

# # Load (robust)
# model, tokenizer = load_trained_model_robust(output_dir)

# # -------------------------
# # INFERENCE: safe device placement for inputs (avoid Triton CPU-pointer errors)
# # -------------------------
# import re

# def get_model_cuda_device(model):
#     """Return the first CUDA device used by model parameters (torch.device) or None."""
#     try:
#         for p in model.parameters():
#             if getattr(p, "device", None) is not None and p.device.type == "cuda":
#                 return p.device
#     except Exception:
#         pass
#     return None

# def analyze_java_code(model, tokenizer, java_code, max_length=4096):
#     """
#     Tokenize on CPU, then move inputs to the GPU device used by model (if any).
#     Generate and decode prediction. Returns dict: vulnerable (0/1), cwe or None, raw_output.
#     """
#     prompt = (
#         "<|start_header_id|>user<|end_header_id|>\n"
#         "Analyze the following Java method for security vulnerabilities.\n"
#         "If it is vulnerable, identify the CWE category. Otherwise, respond 'SAFE'.\n\n"
#         f"```java\n{java_code}\n```\n"
#         "<|start_header_id|>assistant<|end_header_id|>\n"
#     )
#     # Tokenize on CPU
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)

#     # Determine device to place input tensors on
#     model_cuda_device = get_model_cuda_device(model)
#     if model_cuda_device is not None:
#         target = model_cuda_device
#     else:
#         target = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

#     # Move inputs to target device (Triton kernels require GPU tensors if model uses Triton)
#     inputs = {k: v.to(target) for k, v in inputs.items()}

#     with torch.no_grad():
#         outputs = model.generate(**inputs, max_new_tokens=128, temperature=0.2, do_sample=False)

#     # Normalize output to tensor of token ids
#     if isinstance(outputs, (list, tuple)):
#         seq = outputs[0]
#     else:
#         seq = outputs
#     if hasattr(seq, "sequences"):
#         seq = seq.sequences

#     # Ensure we get the first sequence and move to CPU for decoding
#     seq_ids = seq[0].detach().cpu()
#     prediction = tokenizer.decode(seq_ids, skip_special_tokens=True).strip()

#     # Interpret prediction
#     if "SAFE" in prediction.upper():
#         return {"vulnerable": 0, "cwe": None, "raw_output": prediction}
#     else:
#         match = re.search(r"CWE[-\s]*([0-9]+)", prediction, flags=re.IGNORECASE)
#         cwe = f"CWE-{match.group(1)}" if match else None
#         return {"vulnerable": 1, "cwe": cwe, "raw_output": prediction}

# # -------------------------
# # EVALUATION
# # -------------------------
# y_true = []
# y_pred = []
# results = []

# print("\nEvaluating model on test split...")
# for sample in test_df.to_dict('records'):
#     code = sample['func_before']
#     label = int(sample['vul'])
#     res = analyze_java_code(model, tokenizer, code)
#     y_true.append(label)
#     y_pred.append(res["vulnerable"])
#     results.append({
#         "id": sample.get("id", "unknown"),
#         "true": label,
#         "pred": res["vulnerable"],
#         "true_cwe": sample["CWE-ID"] if label == 1 else None,
#         "pred_cwe": res["cwe"],
#         "output": res["raw_output"]
#     })

# accuracy = accuracy_score(y_true, y_pred)
# precision = precision_score(y_true, y_pred, zero_division=0)
# recall = recall_score(y_true, y_pred, zero_division=0)
# f1 = f1_score(y_true, y_pred, zero_division=0)
# mcc = matthews_corrcoef(y_true, y_pred) if len(set(y_true)) > 1 else 0.0

# print("\n=== EVALUATION METRICS ===")
# print(f"Accuracy:  {accuracy:.4f}")
# print(f"Precision: {precision:.4f}")
# print(f"Recall:    {recall:.4f}")
# print(f"F1-score:  {f1:.4f}")
# print(f"MCC:       {mcc:.4f}")

# # Save outputs
# os.makedirs(output_dir, exist_ok=True)
# with open(os.path.join(output_dir, "evaluation_metrics.json"), "w") as fo:
#     json.dump({"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "mcc": mcc}, fo, indent=2)

# pd_results = pd.DataFrame(results)
# pd_results.to_csv(os.path.join(output_dir, "detailed_results.csv"), index=False)
# print(f"\nSaved evaluation files to {output_dir}")

# # -------------------------
# # QUICK TEST
# # -------------------------
# test_code = """
# public void processUserInput(String userInput) {
#     String query = "SELECT * FROM users WHERE name = '" + userInput + "'";
#     // Execute query directly (potential SQL injection)
# }
# """
# print("\nQuick test output:")
# print(analyze_java_code(model, tokenizer, test_code))

# torch.cuda.empty_cache()
