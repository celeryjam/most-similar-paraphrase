import os, sys
import torch
import re
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset, Dataset
from torch.utils.data import DataLoader

VARIATION_NUM = 16
QUESTION_NUM = 8792

def collate_fn(batch, tokenizer):
    prompts = [example["variation_gen_prompt"] for example in batch]
    model_inputs = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt")
    metadata = {
        "question": [example["question"] for example in batch],
        "question_id": [example["question_id"] for example in batch],
        "answer": [example["answer"] for example in batch],
    }
    return {**model_inputs, **metadata}

def update_variations(example, updating_obj):
    question_id = example['question_id']
    lookup_question = updating_obj['question_id'] == question_id
    if lookup_question:
        new_variations = updating_obj.get('question_variations', [])
        example['question_variations'] = example['question_variations'] + new_variations
    return example

def main():
    debug = True
    data_name = "gsm8k"
    # data_name = "math500"
    # data_name = "mmlu"
    assert data_name in ("gsm8k", "math500", "mmlu"), "Dataset input not found!!"
    
    model_family = "gemma"
    
    if model_family == "qwen":
        model_name = "Qwen/Qwen3-8B"
    elif model_family == "llama":
        model_name = "meta-llama/Llama-3.1-8B-Instruct"
    elif model_family == "gemma":
        # model_name = "google/gemma-3-4b-it"
        model_name = "google/gemma-3-12b-it"
        
    clean_model_path = re.sub(r'\/', '-', model_name)
    
    question_variation_file_path = f"./data/{data_name}_{clean_model_path}_{QUESTION_NUM}_question_{VARIATION_NUM}_variations.jsonl"
    # os.makedirs(os.path.dirname(question_variation_file_path), exist_ok=True)
    
    data_rows = []
    if os.path.exists(question_variation_file_path):
        print(f"File exists: {question_variation_file_path}")
        lines = []
        with open(question_variation_file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                json_obj = json.loads(line)
                num_of_existing_variations = len(json_obj.get('question_variations', []))
                num_of_required_variations = VARIATION_NUM - num_of_existing_variations
                json_obj['required_variations'] = num_of_required_variations
                data_rows.append(json_obj)
        existing_dataset = Dataset.from_list(data_rows)
    else:
        print(f"File does not exist: {question_variation_file_path}")
        existing_dataset = None
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="./tokenizers/", padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir="./models/", torch_dtype=torch.bfloat16).to(device)
    
    if not existing_dataset:
        if data_name == "gsm8k":
            dataset = GSM8KData.load_dataset()
        elif data_name == "math500":
            dataset = Math500Data.load_dataset()
        elif data_name == "mmlu":
            dataset = MMLUData.load_dataset()
    else:
        dataset = existing_dataset.filter(lambda x: x.get('required_variations', VARIATION_NUM) > 0)
    
    dataset = dataset.map(
        lambda x: prepare_question_variation_input(x, tokenizer, variation_num=x.get('required_variations', VARIATION_NUM)),
        num_proc=1
    )


    batch_size = 16
    data_loader = DataLoader(dataset, batch_size=batch_size, collate_fn=lambda batch: collate_fn(batch, tokenizer))
    
    model.eval()
    with torch.no_grad():
        for batch in data_loader:
            model_inputs = {k: v.to(model.device) for k, v in batch.items() if torch.is_tensor(v)}

            if hasattr(batch['input_ids'], "size"):
                seq_len = batch['input_ids'].size(1)
            
            model_outputs = model.generate(
                **model_inputs,
                max_new_tokens=4096
            )

            output_ids_batch = model_outputs[:, seq_len:]

            for i in range(len(output_ids_batch)):
                output_ids = output_ids_batch[i].tolist()

                # Find last occurrence of </think> token (ID 151668)
                try:
                    index = len(output_ids) - output_ids[::-1].index(151668)
                except ValueError:
                    index = 0

                content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip()

                # Extract question variations
                question_variations = extract_question_variations(content)
                if not question_variations:
                    question_variations = [content]

                # Prepare JSON object
                json_obj = {
                    "question_id": batch["question_id"][i],
                    "question": batch["question"][i],
                    "answer": batch["answer"][i],
                    "question_variations": question_variations,
                }
                if debug:
                    for variation in question_variations:
                        print(f"{variation}\n")
                
                if existing_dataset:
                    existing_dataset = existing_dataset.map(update_variations, fn_kwargs={"updating_obj": json_obj})
                else:
                    # Write one JSON line
                    with open(question_variation_file_path, 'a') as f:
                        f.write(json.dumps(json_obj) + '\n')
                        
    if existing_dataset:
        existing_dataset = existing_dataset.drop(columns=["required_variations"], errors="ignore")
        existing_dataset.to_json(question_variation_file_path, orient="records", lines=True, force_ascii=False)

            
class GSM8KData:
    @classmethod
    def load_dataset(cls, ):
        ds = load_dataset("openai/gsm8k", "main", split="train+test")
        ds = ds.map(lambda x, idx: {"question_id": idx}, with_indices=True, num_proc=os.cpu_count())
        return ds

def prepare_question_variation_input(example, tokenizer, variation_num=VARIATION_NUM):
    question_variation_prompt = (
        f"Rewrite the following math problem into {variation_num} different interpretations "
        "that do not repeat words from the original: "
        )

    messages = [
        {"role": "user", "content": question_variation_prompt + example["question"]}
        ]

    if not hasattr(tokenizer, "apply_chat_template"):
        raise TypeError

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    return {"variation_gen_prompt": text}

class Math500Data:
    @classmethod
    def load_dataset(cls):
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test", cache_dir="data/")
        ds = ds.map(lambda x, idx: {"question_id": idx}, with_indices=True, num_proc=os.cpu_count())
        ds = ds.rename_column("problem", "question")
        ds = ds.rename_column("answer", "extract_answer")
        ds = ds.rename_column("solution", "answer")
        return ds
    
class MMLUData:
    @classmethod
    def load_dataset(cls, ):
        ds = load_dataset("TIGER-Lab/MMLU-STEM", split="test")
        ds = ds.map(lambda x, idx: {"question_id": idx}, with_indices=True, num_proc=os.cpu_count())
        return ds

def prepare_question_variation_input(example, tokenizer, variation_num=VARIATION_NUM):
    question_variation_prompt = (
        f"Rewrite the following math problem into {variation_num} different interpretations "
        "that do not repeat words from the original: "
        )

    messages = [
        {"role": "user", "content": question_variation_prompt + example["question"]}
        ]

    if not hasattr(tokenizer, "apply_chat_template"):
        raise TypeError

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    return {"variation_gen_prompt": text}

def prepare_question_variation_input(example, tokenizer, variation_num=VARIATION_NUM):
    question_variation_prompt = (
        f"Rewrite the following math problem into {variation_num} different interpretations "
        "that do not repeat words from the original: "
        )

    messages = [
        {"role": "user", "content": question_variation_prompt + example["question"]}
        ]

    if not hasattr(tokenizer, "apply_chat_template"):
        raise TypeError

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    return {"variation_gen_prompt": text}



def clean_assistant_prompt(text):
    cleaned = re.sub(r'\n*---.*$', '', text, flags=re.DOTALL)
    return cleaned

def extract_question_variations(text):
    pattern = re.compile(
        # case 1: (**Interpretation ...**) 
        r"\(\*{2}\s*Interpretation\s*\d*\s*[:\-]?\s*(.*?)\s*\*{2}\)"
        r"|(?:\*{2}\s*Interpretation\s*\d*\s*[:\-]?\s*(.*?)\s*\*{2})"
        r"|(?:\(\*{2}\s*(.*?)\s*\*{2}\))"
        r"|(?:\*{2}\s*(.*?)\s*\*{2})"
        r"|(?:\d+\.\s+(.*?)(?=\n+\d+\.|\Z))"
        r"|(?:[-*]\s+(.*?)(?=\n+[-*]|\Z))"
        r"|(?:##\s*Step\s*\d+:\s*Interpretation\s*\d+.*?\n(.*?)(?=\n## Step|\n\n|The final answer|\Z))"
        # case 6: LLM free-text with separators (---) or double newlines
        r"|(?:---\s*\n(.*?)(?=\n---|\Z))"
        r"|(?:\n{2,}(.*?)(?=\n{2,}|\Z))",
        re.IGNORECASE | re.DOTALL | re.MULTILINE
    )

    # common prefixes to remove
    prefixes = [
        "Rewrite the problem as:",
        "Express the problem as:",
        "Find a way to:",
    ]

    # common boilerplate to ignore
    ignore_starts = [
        "sure",
        "let me know", 
    ]

    matches = []
    for m in pattern.finditer(text):
        for g in m.groups():
            if g and g.strip():
                variation = g.strip()
                # skip boilerplate
                if any(variation.lower().startswith(p) for p in ignore_starts):
                    continue
                # remove common prefixes
                for p in prefixes:
                    if variation.lower().startswith(p.lower()):
                        variation = variation[len(p):].strip()
                matches.append(variation)
                break
    return matches


if __name__ == "__main__":
    main()