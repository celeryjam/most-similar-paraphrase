import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
import re
import json
import os
from datasets import load_dataset, load_from_disk, Dataset
import random
from torch.utils.data import DataLoader
from ans_processing import extract_gsm8k_correct_ans, extract_math500_correct_ans, pass_at_n, majority_vote_at_n, extract_gsm8k_ans
from strategy import naive_paraphrase, most_similar_paraphrase
import torch._dynamo

os.environ["PYTORCH_DISABLE_DYNAMO"] = "1"  # Ensure Dynamo is off
torch._dynamo.disable()                      # Disable any active wrappers
try:
    torch._dynamo.reset()
except Exception:
    pass


seed = 123
random.seed(seed)
torch.manual_seed(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# data_name = "math500"
data_name = "gsm8k"
# data_name = "mmlu"

assert data_name in ("gsm8k","math500","mmlu"), f"data_name invalid {data_name}"

num_seq = 16
num_paraphrase = 9

if data_name == "gsm8k":
    max_new_tokens = 512
    batch_size = 4
    question_num = 8792
    variation_num = 16
elif data_name == "math500":
    max_new_tokens = 1024
    batch_size = 1
    question_num = 500
    variation_num = 16
else:
    max_new_tokens = 1024
    batch_size = 2
    question_num = 3153
    variation_num = 16

# model_family = "qwen"
# model_path = "Qwen/Qwen2.5-Math-7B-Instruct"

# model_family = "llama"
# model_path = "meta-llama/Llama-3.1-8B-Instruct"

model_family = "gemma"
# model_path = "google/gemma-3-4b-it"
model_path = "google/gemma-3-12b-it"
    
strategy = "msp"
# strategy = "naive"
assert strategy in {"naive", "msp"}, f"Invalid strategy {strategy}"

partition = "original_dominant"
# partition = "balance"
if strategy == "naive":
    partition = "balance"
assert partition in {"original_dominant", "balance"}, f"Invalid partition {partition}"

if model_family=="qwen":
    top_p = 0.8
    temperature = 0.7
else:
    temperature = 0.6
    top_p = 0.9

    
system_prompt = "You are a helpful math tutor. Please solve the following math problem step by step, and put your final answer within \\boxed{}."

clean_model_path = re.sub(r'\/', '-', model_path)
output_path = f"./data/{data_name}-{clean_model_path}-{num_paraphrase}-variations-{strategy}-paraphrase-{partition}-stochastic-decoding-stable.jsonl"
metrics_path = f"./data/{data_name}-{clean_model_path}-{num_paraphrase}-variations-{strategy}-paraphrase-{partition}-stochastic-decoding-stable-metrics.jsonl"

num_lines = 0
if os.path.exists(output_path):
    print(f"File exists: {output_path}")
    
    with open(output_path, "r", encoding="utf-8") as f:
        last_line = None
        for line in f:
            last_line = line.strip()

    last_row = json.loads(last_line)
    num_lines = last_row.get('question_id', None) + 1
    
    print(f"Number of last question in the file: {num_lines}")
else:
    print(f"File does not exist: {output_path}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir="tokenizers/", padding_side="left")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_path, 
                                             cache_dir="./models/", 
                                             dtype=torch.bfloat16).to(device).eval()


def get_text_embeddings(model, tokenizer, texts):
    model.eval()
    model_inputs = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model(**model_inputs, output_hidden_states=True)
        
    last_hidden_states = outputs.hidden_states[-1]
    pool_embeddings = torch.mean(last_hidden_states, dim=1)
    return pool_embeddings


def text_cosine_similarity(embedding_model, tokenizer, texts):
    embeddings = get_text_embeddings(embedding_model, tokenizer, texts)
    return F.cosine_similarity(embeddings[0].unsqueeze(0), embeddings, dim=1)


def remove_duplicate(texts):
    unique_list = list(dict.fromkeys(texts))
    return unique_list


def batch_sort_variations(batch,
                          model,
                          tokenizer,
                          variation_num=16,
                          threshold=0.8):
    batch_variations = batch.get('question_variations', None)
    
    batch_cosine_similarity_scores = []
    batch_sorted_variations_ids = []
    batch_most_similar_variations = []
    
    for i, variations in enumerate(batch_variations):
        if not variations or variations[0] != batch['question'][i]:
            variations.insert(0, batch['question'][i])
        variations = remove_duplicate(variations)
        sample_cosine_similarity_score = text_cosine_similarity(model, tokenizer, variations).to('cpu')
        batch_cosine_similarity_scores.append(sample_cosine_similarity_score.tolist())
        k = min(variation_num, sample_cosine_similarity_score.size(0))
        top_k = torch.topk(sample_cosine_similarity_score, k)
        indices = top_k.indices.tolist()
        batch_sorted_variations_ids.append(indices)
        most_similar_variations = [variations[idx] for idx in indices if sample_cosine_similarity_score[idx] > threshold]
        batch_most_similar_variations.append(most_similar_variations)
        del sample_cosine_similarity_score, top_k
        torch.cuda.empty_cache()  # frees unused GPU memory
    
    return {"cosine_similarity": batch_cosine_similarity_scores, 
            "most_similar_variation_ids": batch_sorted_variations_ids, 
            "most_similar_variations": batch_most_similar_variations}


def add_question_variations(example):
    return {"question_variations": [example['question']] + example['question_variations']}


def apply_chat_template_to_example(variation):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": variation}
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        return prompt
    
    
def apply_chat_template_to_example(variation, choices=None):
        if data_name == "mmlu" and choices:
            question = variation
            choices_text = "\n".join([f"{i+1}. {c}" for i, c in enumerate(choices)])
            question = f"""You are answering a multiple-choice STEM exam question.
                Think carefully step by step, but give your final answer in the format:

                Final Answer: \\boxed{{X}}

                Where X is the number of the correct choice.

                Question: {question}

                Choices:
                {choices_text}
                """
            messages = [
                {"role": "user", "content": question}
            ]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": variation}
            ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        return prompt
    
        
def collate_fn(
    batch,
    tokenizer,
    strategy,
    num_paraphrase,
    num_seq,
    partition="original_dominant"
):
    """
    Collate function for preparing paraphrase-based inputs.

    Args:
        batch (list[dict]): Dataset batch, each containing question, choices, etc.
        tokenizer: Hugging Face tokenizer.
        strategy (str): "msp" (most similar paraphrases) or "naive".
        num_paraphrase (int): Number of paraphrases to select.
        num_seq (int): Total number of sequences.
        partition (str, optional): Partition strategy for "msp".
        device (str or torch.device, optional): Device to place tensors on.

    Returns:
        dict: Tokenized model inputs + metadata.
    """
    prompts = []
    metadata = []
    num_of_seq_return = None
    num_variations = None
    
    for example in batch:
        # Pick paraphrases depending on strategy
        if strategy == "msp":
            paraphrases = example.get("most_similar_variations", [])
            if example["question"] not in paraphrases:
                paraphrases = [example["question"]] + paraphrases
                
            if len(paraphrases) < num_paraphrase:
                print(
                    f"[Warn] Not enough paraphrases for question {example['question_id']}. Skipping."
                )
                continue
            variations, num_of_seq_return = most_similar_paraphrase(
                paraphrases, num_seq=num_seq, num_select=num_paraphrase, partition=partition
            )
            num_variations = len(variations)
            
        elif strategy == "naive":
            paraphrases = example.get("question_variations", [])
            if example["question"] not in paraphrases:
                paraphrases = [example["question"]] + paraphrases
                
            if len(paraphrases) < num_paraphrase:
                print(
                    f"[Warn] Not enough paraphrases for question {example['question_id']}. Skipping."
                )
                continue
            
            variations, num_of_seq_return = naive_paraphrase(
                paraphrases, num_seq=num_seq, num_select=num_paraphrase
            )
            
            num_variations = len(variations)
            
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Format prompts
        choices = example.get("choices", None)
        variations = [
            apply_chat_template_to_example(variation, choices) for variation in variations
        ]
        prompts.extend(variations)

        # Collect metadata only for kept examples
        metadata.append(example)
        
    if not prompts:
        return {}
    
    # Tokenize
    model_inputs = tokenizer(
        prompts, padding=True, truncation=True, max_length=256, return_tensors="pt"
    ).to(device)

    # Build metadata dict
    meta_dict = {
        "question_id": [ex["question_id"] for ex in metadata],
        "question": [ex["question"] for ex in metadata],
        "answer": [ex["answer"] for ex in metadata],
        "choices": [ex.get("choices", None) for ex in metadata],
        "question_variations": [ex["question_variations"] for ex in metadata],
        "cosine_similarity": [ex.get("cosine_similarity", None) for ex in metadata],
        "most_similar_variations": [ex["most_similar_variations"] for ex in metadata],
        "most_similar_variation_ids": [ex["most_similar_variation_ids"] for ex in metadata],
        "num_return_sequences": num_of_seq_return,
        "num_prompts": num_variations,
    }

    return {**model_inputs, **meta_dict}


def main():
    
    print(torch._dynamo.is_dynamo_supported())
    print(torch.compiler.is_compiling())
 
    try:
        question_variations_ds = load_dataset("json", data_files=f"data/{data_name}_{clean_model_path}_most_similar_paraphrase.jsonl",split="train")
    except:
        if model_family == "qwen": 
            question_variation_file_path = f"data/{data_name}_Qwen-Qwen3-8B_{question_num}_question_{variation_num}_variations.jsonl"
            question_variations_ds = load_dataset('json', data_files=question_variation_file_path, split="train")
        else:
            question_variation_file_path = f"data/{data_name}_{clean_model_path}_{question_num}_question_{variation_num}_variations.jsonl"
            question_variations_ds = load_dataset('json', data_files=question_variation_file_path, split="train")
        print(question_variation_file_path)
        question_variations_ds = question_variations_ds.map(batch_sort_variations, fn_kwargs={"model": model, "tokenizer": tokenizer}, batched=True, batch_size=1)
        question_variations_ds.to_json(f"data/{data_name}_{clean_model_path}_most_similar_paraphrase.jsonl", orient="records", lines=True, force_ascii=False)

    question_variations_ds = question_variations_ds.select(range(num_lines, question_num))
    
    data_loader = DataLoader(question_variations_ds, batch_size=batch_size, collate_fn= lambda batch: collate_fn(batch, tokenizer, strategy, num_paraphrase, num_seq, partition))

    model.eval()
    for batch in data_loader:
        
        if not batch or all(v is None or (torch.is_tensor(v) and v.numel() == 0) for v in batch.values()):
            continue
        
        num_return_sequences = batch['num_return_sequences']
        num_prompts = batch['num_prompts']

        model_inputs = {k: v.to(model.device) for k, v in batch.items() if torch.is_tensor(v)}

        # model.generate = torch._dynamo.disable(model.generate)
        
        with torch.inference_mode():
            generated_ids = model.generate(**model_inputs, 
                                        max_new_tokens=max_new_tokens, 
                                        num_return_sequences=num_return_sequences, 
                                        top_p=top_p,
                                        temperature=temperature, 
                                        do_sample=True,
                                        bos_token_id=tokenizer.bos_token_id,
                                        eos_token_id=tokenizer.eos_token_id,
                                        pad_token_id=tokenizer.pad_token_id,
                                        # use_cache=model_family != "gemma",
                                        )
        
        generated_ids = generated_ids.cpu()
            
        batch_decoded_outputs = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        
        for i in range(len(batch['question_id'])):
            start = i * num_return_sequences * num_prompts
            end = (i + 1) * num_return_sequences * num_prompts
            generated_answers = batch_decoded_outputs[start:end]
            
            if data_name == "gsm8k":
                correct_ans = extract_gsm8k_ans(extract_gsm8k_correct_ans(batch["answer"][i]))
                extract_answers = [extract_gsm8k_ans(ans) for ans in generated_answers]
            elif data_name == "math500":
                correct_ans = extract_math500_correct_ans(batch["answer"][i])
                extract_answers = [extract_math500_correct_ans(ans) for ans in generated_answers]
            else:
                # mmlu
                correct_ans = float(batch["answer"][i]) + 1
                extract_answers = [extract_gsm8k_ans(ans) for ans in generated_answers]
            
            answer = batch["answer"][i]
            
            json_obj = {
                        "question_id": batch["question_id"][i],
                        "question": batch["question"][i],
                        "answer": answer,
                        "correct_answer": correct_ans,
                        "question_variations": batch["question_variations"][i],
                        "cosine_similarity": batch["cosine_similarity"][i],
                        "most_similar_variations": batch["most_similar_variations"][i],
                        "most_similar_variation_ids": batch["most_similar_variation_ids"][i],
                        "responses": generated_answers,
                        "extract_gen_ans": extract_answers
                    }
            
            # reorder the sequence of answers to calculate metrics mainly for majority voting
            # return sequences are now coupled by the same input
            # we need to break this order and recouple with the mix of all different inputs
            ordered_extract_answers = []
            for j in range(num_return_sequences):
                ordered_extract_answers.extend(extract_answers[j::num_return_sequences])

            metrics = {}
            metrics['question_id'] = batch["question_id"][i]
            metrics.update(majority_vote_at_n(ordered_extract_answers, correct_ans, n_list = [1,2,4,8,16]))
            metrics.update(pass_at_n(ordered_extract_answers, correct_ans, n_list = [1,2,4,8,16]))

            with open(output_path, 'a') as f:
                f.write(json.dumps(json_obj) + '\n')
            with open(metrics_path, 'a') as f:
                f.write(json.dumps(metrics) + '\n')

if __name__ == "__main__":
    main()



