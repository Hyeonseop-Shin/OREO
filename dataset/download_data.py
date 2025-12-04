"""
Download and prepare reasoning datasets (GSM8K, MATH)
"""

import os
import json
import argparse
from datasets import load_dataset
from pathlib import Path


def download_gsm8k(output_dir="dataset"):
    """Download GSM8K dataset and save as JSONL"""
    print("Downloading GSM8K dataset...")

    # Load dataset from HuggingFace
    dataset = load_dataset("gsm8k", "main")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Process and save train split
    train_file = os.path.join(output_dir, "gsm8k_train.jsonl")
    with open(train_file, 'w', encoding='utf-8') as f:
        for example in dataset['train']:
            # GSM8K format: {"question": "...", "answer": "#### 42"}
            # Extract final answer from "#### X" format
            answer_text = example['answer']
            final_answer = answer_text.split('####')[-1].strip()

            data = {
                "problem": example['question'],
                "solution": answer_text.split('####')[0].strip(),  # Steps before ####
                "answer": final_answer,
            }
            f.write(json.dumps(data, ensure_ascii=False) + '\n')

    print(f"Saved {len(dataset['train'])} training examples to {train_file}")

    # Process and save test split
    test_file = os.path.join(output_dir, "gsm8k_test.jsonl")
    with open(test_file, 'w', encoding='utf-8') as f:
        for example in dataset['test']:
            answer_text = example['answer']
            final_answer = answer_text.split('####')[-1].strip()

            data = {
                "problem": example['question'],
                "solution": answer_text.split('####')[0].strip(),
                "answer": final_answer,
            }
            f.write(json.dumps(data, ensure_ascii=False) + '\n')

    print(f"Saved {len(dataset['test'])} test examples to {test_file}")
    print(f"GSM8K dataset downloaded successfully!")

    return train_file, test_file


def download_math(output_dir="dataset"):
    """Download MATH dataset and save as JSONL"""
    print("Downloading MATH dataset...")

    try:
        # Load dataset from HuggingFace
        dataset = load_dataset("hendrycks/competition_math")

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Process and save train split
        train_file = os.path.join(output_dir, "math_train.jsonl")
        with open(train_file, 'w', encoding='utf-8') as f:
            for example in dataset['train']:
                data = {
                    "problem": example['problem'],
                    "solution": example['solution'],
                    "answer": example['answer'],
                    "level": example.get('level', ''),
                    "type": example.get('type', ''),
                }
                f.write(json.dumps(data, ensure_ascii=False) + '\n')

        print(f"Saved {len(dataset['train'])} training examples to {train_file}")

        # Process and save test split
        test_file = os.path.join(output_dir, "math_test.jsonl")
        with open(test_file, 'w', encoding='utf-8') as f:
            for example in dataset['test']:
                data = {
                    "problem": example['problem'],
                    "solution": example['solution'],
                    "answer": example['answer'],
                    "level": example.get('level', ''),
                    "type": example.get('type', ''),
                }
                f.write(json.dumps(data, ensure_ascii=False) + '\n')

        print(f"Saved {len(dataset['test'])} test examples to {test_file}")
        print(f"MATH dataset downloaded successfully!")

        return train_file, test_file

    except Exception as e:
        print(f"Failed to download MATH dataset: {e}")
        print("You can manually download from: https://github.com/hendrycks/math")
        return None, None


def create_small_test_dataset(output_dir="dataset"):
    """Create a small synthetic dataset for quick testing"""
    print("Creating small test dataset...")

    os.makedirs(output_dir, exist_ok=True)
    test_file = os.path.join(output_dir, "test_data_small.jsonl")

    # Simple math problems for testing
    test_data = [
        {"problem": "What is 2 + 2?", "solution": "2 + 2 = 4", "answer": "4"},
        {"problem": "What is 5 * 3?", "solution": "5 * 3 = 15", "answer": "15"},
        {"problem": "What is 10 - 7?", "solution": "10 - 7 = 3", "answer": "3"},
        {"problem": "What is 20 / 4?", "solution": "20 / 4 = 5", "answer": "5"},
        {"problem": "What is 3 + 5 * 2?", "solution": "Following order of operations: 5 * 2 = 10, then 3 + 10 = 13", "answer": "13"},
        {"problem": "If John has 3 apples and Mary gives him 2 more, how many apples does John have?",
         "solution": "John starts with 3 apples. Mary gives him 2 more. 3 + 2 = 5", "answer": "5"},
        {"problem": "What is 25% of 80?", "solution": "25% = 0.25. 0.25 * 80 = 20", "answer": "20"},
        {"problem": "What is 12 / 3 + 4?", "solution": "12 / 3 = 4, then 4 + 4 = 8", "answer": "8"},
        {"problem": "What is 7 * 7?", "solution": "7 * 7 = 49", "answer": "49"},
        {"problem": "What is 100 - 35?", "solution": "100 - 35 = 65", "answer": "65"},
    ]

    with open(test_file, 'w', encoding='utf-8') as f:
        for data in test_data:
            f.write(json.dumps(data, ensure_ascii=False) + '\n')

    print(f"Created small test dataset with {len(test_data)} examples: {test_file}")
    return test_file


def main():
    parser = argparse.ArgumentParser(description="Download reasoning datasets")
    parser.add_argument('--dataset', type=str, default='gsm8k', choices=['gsm8k', 'math', 'test', 'all'],
                        help='Dataset to download')
    parser.add_argument('--output_dir', type=str, default='dataset',
                        help='Output directory for datasets')

    args = parser.parse_args()

    if args.dataset == 'gsm8k' or args.dataset == 'all':
        download_gsm8k(args.output_dir)

    if args.dataset == 'math' or args.dataset == 'all':
        download_math(args.output_dir)

    if args.dataset == 'test' or args.dataset == 'all':
        create_small_test_dataset(args.output_dir)

    print("\nDataset download complete!")


if __name__ == "__main__":
    main()
