"""
Simple script to create test data without dependencies
"""
import json
import os

# Create dataset directory
os.makedirs('dataset', exist_ok=True)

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

# Save as JSONL
output_file = 'dataset/test_data_small.jsonl'
with open(output_file, 'w', encoding='utf-8') as f:
    for data in test_data:
        f.write(json.dumps(data, ensure_ascii=False) + '\n')

print(f"Created test dataset with {len(test_data)} examples")
print(f"Saved to: {output_file}")
