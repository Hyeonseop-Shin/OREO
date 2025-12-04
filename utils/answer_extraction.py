"""
Answer Extraction Utilities
Extract final answers from generated reasoning text
"""

import re


def extract_boxed_answer(text):
    """
    Extract answer from LaTeX \\boxed{...} notation

    Args:
        text: Generated text containing boxed answer

    Returns:
        answer: Extracted answer string (or empty string if not found)
    """
    # Look for \\boxed{...}
    pattern = r'\\boxed\{([^}]+)\}'
    match = re.search(pattern, text)

    if match:
        return match.group(1).strip()

    return ""


def extract_final_answer(text):
    """
    Extract final answer from generated text using multiple strategies

    Tries in order:
    1. \\boxed{answer}
    2. "The answer is X"
    3. #### X (GSM8K format)
    4. Last number in text

    Args:
        text: Generated reasoning text

    Returns:
        answer: Extracted answer (normalized)
    """

    # Strategy 1: Boxed answer
    boxed = extract_boxed_answer(text)
    if boxed:
        return normalize_answer(boxed)

    # Strategy 2: "The answer is X"
    answer_patterns = [
        r'[Tt]he answer is[:\s]+([0-9\.\-,]+)',
        r'[Aa]nswer[:\s]+([0-9\.\-,]+)',
        r'[Ff]inal answer[:\s]+([0-9\.\-,]+)',
    ]

    for pattern in answer_patterns:
        match = re.search(pattern, text)
        if match:
            return normalize_answer(match.group(1))

    # Strategy 3: #### X format (GSM8K)
    hash_match = re.search(r'####\s*([0-9\.\-,]+)', text)
    if hash_match:
        return normalize_answer(hash_match.group(1))

    # Strategy 4: Last number in text
    numbers = re.findall(r'-?[0-9]+\.?[0-9]*', text)
    if numbers:
        return normalize_answer(numbers[-1])

    # No answer found
    return ""


def normalize_answer(answer):
    """
    Normalize answer for comparison

    Args:
        answer: Raw answer string

    Returns:
        normalized: Normalized answer string
    """
    # Remove commas, dollar signs, percent signs
    normalized = str(answer).strip()
    normalized = normalized.replace(',', '')
    normalized = normalized.replace('$', '')
    normalized = normalized.replace('%', '')
    normalized = normalized.strip()

    return normalized


def check_answer_correctness(predicted, ground_truth, tolerance=1e-3):
    """
    Check if predicted answer matches ground truth

    Handles both numeric and string comparisons

    Args:
        predicted: Predicted answer
        ground_truth: Ground truth answer
        tolerance: Tolerance for numeric comparison

    Returns:
        is_correct: Boolean
    """

    # Normalize both
    pred = normalize_answer(predicted)
    gt = normalize_answer(ground_truth)

    # Empty check
    if not pred or not gt:
        return False

    # Exact string match
    if pred == gt:
        return True

    # Try numeric comparison
    try:
        pred_num = float(pred)
        gt_num = float(gt)
        return abs(pred_num - gt_num) < tolerance
    except:
        pass

    # Case-insensitive string match
    if pred.lower() == gt.lower():
        return True

    return False


def extract_answer_from_batch(texts, ground_truths=None):
    """
    Extract answers from a batch of generated texts

    Args:
        texts: List of generated text strings
        ground_truths: Optional list of ground truth answers

    Returns:
        predictions: List of predicted answers
        correct_flags: List of correctness flags (if ground_truths provided)
    """

    predictions = []
    correct_flags = []

    for i, text in enumerate(texts):
        pred = extract_final_answer(text)
        predictions.append(pred)

        if ground_truths is not None:
            is_correct = check_answer_correctness(pred, ground_truths[i])
            correct_flags.append(is_correct)

    if ground_truths is not None:
        return predictions, correct_flags
    else:
        return predictions
