"""
Text Generation Utilities for OREO
Handles autoregressive generation with various sampling strategies
"""

import torch
from typing import Optional, List


def generate_reasoning_trajectory(
    policy_model,
    tokenizer,
    problem,
    max_new_tokens=512,
    temperature=0.7,
    top_p=0.9,
    top_k=50,
    num_beams=1,
    do_sample=True,
    device='cuda',
):
    """
    Generate a reasoning trajectory for a given problem

    Args:
        policy_model: Policy model (for generation)
        tokenizer: Tokenizer
        problem: Problem text (string)
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        top_k: Top-k sampling parameter
        num_beams: Number of beams for beam search
        do_sample: Whether to use sampling (vs greedy/beam)
        device: Device

    Returns:
        generated_text: Generated solution text
        generated_ids: Generated token IDs
    """

    # Create prompt
    prompt = f"Problem: {problem}\n\nSolution: Let's solve this step by step.\n"

    # Tokenize
    inputs = tokenizer(prompt, return_tensors='pt')
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)

    # Generate
    policy_model.eval()
    with torch.no_grad():
        outputs = policy_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            top_k=top_k if do_sample else 50,
            num_beams=num_beams,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Remove prompt from generated text
    solution = generated_text[len(prompt):]

    return solution, outputs[0]


def batch_generate(
    policy_model,
    tokenizer,
    problems,
    max_new_tokens=512,
    temperature=0.7,
    top_p=0.9,
    top_k=50,
    batch_size=8,
    device='cuda',
):
    """
    Batch generation for multiple problems

    Args:
        policy_model: Policy model
        tokenizer: Tokenizer
        problems: List of problem texts
        max_new_tokens: Maximum new tokens
        temperature: Sampling temperature
        top_p: Nucleus sampling
        top_k: Top-k sampling
        batch_size: Batch size
        device: Device

    Returns:
        solutions: List of generated solutions
    """

    policy_model.eval()
    solutions = []

    for i in range(0, len(problems), batch_size):
        batch_problems = problems[i:i+batch_size]

        # Create prompts
        prompts = [f"Problem: {p}\n\nSolution: Let's solve this step by step.\n" for p in batch_problems]

        # Tokenize
        inputs = tokenizer(prompts, return_tensors='pt', padding=True, truncation=True)
        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)

        # Generate
        with torch.no_grad():
            outputs = policy_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # Decode
        for j, output in enumerate(outputs):
            generated_text = tokenizer.decode(output, skip_special_tokens=True)
            solution = generated_text[len(prompts[j]):]
            solutions.append(solution)

    return solutions
