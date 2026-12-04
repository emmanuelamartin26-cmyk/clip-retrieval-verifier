from __future__ import annotations

import math
from collections.abc import Sequence


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or len(left) != len(right):
        raise ValueError("Embeddings must be non-empty and have the same dimensions.")

    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("Embeddings must have non-zero length.")
    return dot_product / (left_norm * right_norm)


def is_alt_text_mismatch(
    image_embedding: Sequence[float],
    alt_text_embedding: Sequence[float],
    threshold: float,
) -> bool:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("The review threshold must be between 0 and 1.")
    return cosine_similarity(image_embedding, alt_text_embedding) < threshold
