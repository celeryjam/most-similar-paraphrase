import torch
import gc
import json
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.configuration_utils import GenerationConfig
from datasets import Dataset, load_dataset, load_from_disk
from utils import gpu_logger
from accelerate import Accelerator
from ans_processing import extract_gsm8k_ans, extract_gsm8k_correct_ans, extract_math500_correct_ans, majority_vote_at_n, pass_at_n
import os
import re
import torch._dynamo

os.environ["PYTORCH_DISABLE_DYNAMO"] = "1"  # Ensure Dynamo is off
torch._dynamo.disable()                      # Disable any active wrappers
try:
    torch._dynamo.reset()
except Exception:
    pass



def main():
    
    VARIATION_NUM = 16
    # data_name = "math500"
    data_name = "gsm8k"
    # data_name = "mmlu"
    assert data_name in ("gsm8k", "math500", "mmlu"), f"data name invalid {data_name}"
    
    seed = 123
    torch.manual_seed(seed)
    
    if data_name == "gsm8k":
        max_new_tokens = 512
        batch_size = 4
        QUESTION_NUM = 8792
    elif data_name == "mmlu":
        max_new_tokens = 1024
        batch_size = 4
        QUESTION_NUM = 3153
    else:
        max_new_tokens = 1024
        batch_size = 4
        QUESTION_NUM = 500
    
    
    # model_family = "qwen"
    # model_path = "Qwen/Qwen2.5-Math-7B-Instruct"


    # model_family = "llama"
    # model_path = "meta-llama/Llama-3.1-8B-Instruct"
    
    model_family = "gemma"
    # model_path = "google/gemma-3-4b-it"
    model_path = "google/gemma-3-12b-it"

    if model_family=="qwen":
        top_p = 0.8
        temperature = 0.7
    elif model_family=="llama":
        temperature = 0.6
        top_p = 0.9
    elif model_family=="gemma":
        temperature = 0.6
        top_p = 0.9
        torch._dynamo.config.cache_size_limit = 64
    clean_model_path = re.sub(r'\/', '-', model_path)
    output_path = f"./data/{data_name}_{clean_model_path}_normal_output_stochastic_decoding_stable_decoding.jsonl"

    # accelerator = Accelerator()
    # device = accelerator.device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = AutoModelForCausalLM.from_pretrained(model_path, cache_dir="./models/", dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir="./tokenizers/", padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    
    generation_config = GenerationConfig(
        do_sample=True,
        num_return_sequences=16,
        max_new_tokens=max_new_tokens,
        top_p=top_p,
        temperature=temperature,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token=tokenizer.pad_token_id,
        )

    system_prompt = "You are a helpful math tutor. Please solve the following math problem step by step, and put your final answer within \\boxed{}."
    
    def apply_chat_template_to_example(example):
        if data_name == "mmlu":
            question = example['question']
            choices = example['choices']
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
                # {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["question"]}
            ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        return {"prompt": prompt}
    
    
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
        
    if model_family=="qwen":
        ds = load_dataset('json', data_files=f"data/{data_name}_Qwen-Qwen3-8B_{QUESTION_NUM}_question_{VARIATION_NUM}_variations.jsonl", split="train")
    else:
        ds = load_dataset('json', data_files=f"data/{data_name}_{clean_model_path}_{QUESTION_NUM}_question_{VARIATION_NUM}_variations.jsonl", split="train")
    ds = ds.map(apply_chat_template_to_example, batched=False)

    ds = ds.select(range(num_lines, QUESTION_NUM))

    def collate_fn(batch):
        prompts = [example['prompt'] for example in batch]
        questions = [example['question'] for example in batch]
        question_ids = [example["question_id"] for example in batch]
        answers = [example["answer"] for example in batch]
        return {'prompt': prompts, 'question': questions, 'question_id': question_ids, "answer": answers}
    
    eval_dataloader = DataLoader(ds, batch_size=batch_size, collate_fn=collate_fn)

    with torch.no_grad():
        for batch in eval_dataloader:
            responses = []
            model_inputs = tokenizer(batch["prompt"], return_tensors="pt", padding=True, truncation=True).to(model.device)

            output = model.generate(
                **model_inputs,
                generation_config=generation_config,
                return_dict_in_generate=True
            )
            
            generated_ids = output.sequences[:, model_inputs.input_ids.shape[1]:]
       
            responses = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            
           
            
            for i, (question, question_id, answer) in enumerate(zip(batch["question"], batch["question_id"], batch["answer"])):
                sample_responses = responses[i*16:(i+1)*16]
                if data_name == "gsm8k":
                    correct_ans = extract_gsm8k_ans(extract_gsm8k_correct_ans(answer))
                    extract_answers = [extract_gsm8k_ans(ans) for ans in sample_responses]
                elif data_name == "math500":
                    correct_ans = extract_math500_correct_ans(answer)
                    extract_answers = [extract_math500_correct_ans(ans) for ans in sample_responses]
                else:
                    # mmlu
                    correct_ans = float(answer) + 1
                    extract_answers = [extract_gsm8k_ans(ans) for ans in sample_responses]
                line = {
                    "question_id": question_id,
                    "question": question,
                    "answer": answer,
                    "correct_answer": correct_ans,
                    "output": sample_responses,
                    "extract_gen_ans": extract_answers
                }
                with open(output_path, "a") as f:
                    f.write(json.dumps(line) + "\n")
                # print(sample_responses)
                
                metrics = {}
                metrics['question_id'] = question_id
                metrics.update(majority_vote_at_n(extract_answers, correct_ans, n_list = [1,2,4,8,16]))
                metrics.update(pass_at_n(extract_answers, correct_ans, n_list = [1,2,4,8,16]))
            
                with open(f"./data/{data_name}-{clean_model_path}-stochastic-decoding-stable-metrics.jsonl", 'a') as f:
                    f.write(json.dumps(metrics) + '\n')
                    
            
                


if __name__ == "__main__":
    main()