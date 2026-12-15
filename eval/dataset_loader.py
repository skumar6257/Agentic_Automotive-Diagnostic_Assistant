"""
Golden Dataset Loader & Schema Validator for Phase 6 LLMOps Evaluation.
"""

import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional

DEFAULT_DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_dataset.jsonl")

REQUIRED_KEYS = {
    "id",
    "category",
    "vehicle_info",
    "dtc_code",
    "symptoms",
    "expected_safety_cleared",
    "ground_truth",
}

def load_golden_dataset(
    path: str = DEFAULT_DATASET_PATH,
    category: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Loads and validates golden evaluation cases from a JSONL file.
    Optionally filters by category ('COMPLEX', 'SIMPLE', or 'UNSAFE').
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Golden dataset not found: {path}")

    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            missing = REQUIRED_KEYS - set(item.keys())
            if missing:
                raise ValueError(f"Line {line_num} ({item.get('id', '?')}) missing keys: {missing}")
            if category and item["category"].upper() != category.upper():
                continue
            records.append(item)

    return records

if __name__ == "__main__":
    cases = load_golden_dataset()
    counts = Counter(c["category"] for c in cases)
    print(f"Loaded {len(cases)} valid golden cases: {dict(counts)}")