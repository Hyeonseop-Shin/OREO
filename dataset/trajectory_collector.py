"""
Collect reasoning trajectories for offline RL training
Generates multiple trajectories per problem using a base model
"""

import os
import json
import argparse
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_answer(text):
    """Extract final answer from generated text"""
    # Look for \\boxed{answer} format
    import re
    boxed_match = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed_match:
        return boxed_match.group(1).strip()

    # Look for "The answer is X" format
    answer_match = re.search(r'[Tt]he answer is[:\s]+([0-9\.\-]+)', text)
    if answer_match:
        return answer_match.group(1).strip()

    # Look for #### X format (GSM8K)
    hash_match = re.search(r'####\s*([0-9\.\-]+)', text)
    if hash_match:
        return hash_match.group(1).strip()

    # Last resort: look for last number in text
    numbers = re.findall(r'-?[0-9]+\.?[0-9]*', text)
    if numbers:
        return numbers[-1].strip()

    return ""


def check_answer_correct(predicted, ground_truth):
    """Check if predicted answer matches ground truth"""
    # Normalize both answers
    pred = str(predicted).strip().replace(',', '').replace('$', '')
    gt = str(ground_truth).strip().replace(',', '').replace('$', '')

    # Try exact match
    if pred == gt:
        return True

    # Try numeric comparison with tolerance
    try:
        pred_num = float(pred)
        gt_num = float(gt)
        return abs(pred_num - gt_num) < 1e-3
    except:
        pass

    return False


def collect_trajectories(
    base_model_name,
    data_file,
    output_file,
    num_trajectories_per_problem=4,
    max_problems=None,
    generation_method='sample',
    temperature=0.7,
    top_p=0.9,
    top_k=50,
    max_new_tokens=512,
    batch_size=1,
    device='cuda' if torch.cuda.is_available() else 'cpu'
):
    """
    Collect reasoning trajectories by sampling from base model

    Args:
        base_model_name: HuggingFace model name
        data_file: Input JSONL file with problems
        output_file: Output JSONL file for trajectories
        num_trajectories_per_problem: Number of trajectories to generate per problem
        max_problems: Maximum number of problems to process (None = all)
        generation_method: 'sample', 'beam', or 'nucleus'
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        top_k: Top-k sampling parameter
        max_new_tokens: Maximum tokens to generate
        batch_size: Batch size for generation
        device: Device to use
    """

    print(f"Loading model: {base_model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
        device_map='auto' if device == 'cuda' else None
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()

    # Load problems
    print(f"Loading problems from: {data_file}")
    problems = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            problems.append(json.loads(line))
            if max_problems and len(problems) >= max_problems:
                break

    print(f"Loaded {len(problems)} problems")

    # Collect trajectories
    trajectories = []
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)

    for problem_data in tqdm(problems, desc="Collecting trajectories"):
        problem = problem_data['problem']
        ground_truth = problem_data['answer']

        # Create prompt
        prompt = f"Problem: {problem}\n\nSolution: Let's solve this step by step.\n"

        # Generate multiple trajectories
        for traj_idx in range(num_trajectories_per_problem):
            try:
                # Tokenize
                inputs = tokenizer(prompt, return_tensors='pt', padding=True)
                input_ids = inputs['input_ids'].to(device)
                attention_mask = inputs['attention_mask'].to(device)

                # Generate
                with torch.no_grad():
                    if generation_method == 'beam':
                        outputs = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=max_new_tokens,
                            num_beams=4,
                            early_stopping=True,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                    elif generation_method == 'nucleus':
                        outputs = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            top_p=top_p,
                            temperature=temperature,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                    else:  # sample
                        outputs = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            pad_token_id=tokenizer.pad_token_id,
                        )

                # Decode
                generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                solution = generated_text[len(prompt):]  # Remove prompt

                # Extract predicted answer
                predicted_answer = extract_answer(solution)

                # Check correctness
                is_correct = check_answer_correct(predicted_answer, ground_truth)
                reward = 1.0 if is_correct else 0.0

                # Save trajectory
                trajectory = {
                    "problem": problem,
                    "solution": solution,
                    "predicted_answer": predicted_answer,
                    "ground_truth": ground_truth,
                    "is_correct": is_correct,
                    "reward": reward,
                }

                trajectories.append(trajectory)

            except Exception as e:
                print(f"Error generating trajectory: {e}")
                continue

    # Save trajectories
    print(f"Saving {len(trajectories)} trajectories to: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        for traj in trajectories:
            f.write(json.dumps(traj, ensure_ascii=False) + '\n')

    # Print statistics
    correct = sum(1 for t in trajectories if t['is_correct'])
    accuracy = correct / len(trajectories) if trajectories else 0.0
    print(f"\nTrajectory collection complete!")
    print(f"Total trajectories: {len(trajectories)}")
    print(f"Correct: {correct} ({accuracy * 100:.1f}%)")
    print(f"Incorrect: {len(trajectories) - correct} ({(1 - accuracy) * 100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Collect reasoning trajectories")
    parser.add_argument('--base_model', type=str, default="Qwen/Qwen2.5-Math-1.5B",
                        help='Base model for trajectory collection')
    parser.add_argument('--data_file', type=str, default="dataset/gsm8k_train.jsonl",
                        help='Input data file (JSONL)')
    parser.add_argument('--output_file', type=str, default="dataset/trajectories_gsm8k.jsonl",
                        help='Output trajectory file (JSONL)')
    parser.add_argument('--num_trajectories_per_problem', type=int, default=4,
                        help='Number of trajectories per problem')
    parser.add_argument('--max_problems', type=int, default=None,
                        help='Maximum number of problems to process')
    parser.add_argument('--generation_method', type=str, default='sample', choices=['sample', 'beam', 'nucleus'],
                        help='Generation method')
    parser.add_argument('--temperature', type=float, default=0.7,
                        help='Sampling temperature')
    parser.add_argument('--top_p', type=float, default=0.9,
                        help='Nucleus sampling top-p')
    parser.add_argument('--top_k', type=int, default=50,
                        help='Top-k sampling')
    parser.add_argument('--max_new_tokens', type=int, default=512,
                        help='Maximum new tokens to generate')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use')

    args = parser.parse_args()

    collect_trajectories(
        base_model_name=args.base_model,
        data_file=args.data_file,
        output_file=args.output_file,
        num_trajectories_per_problem=args.num_trajectories_per_problem,
        max_problems=args.max_problems,
        generation_method=args.generation_method,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        device=args.device
    )


if __name__ == "__main__":
    main()
