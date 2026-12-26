"""Measure a search function against questions with known answers (section 8)."""
from collections.abc import Callable
from dataclasses import dataclass

from .kb import Question


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return sum(1 for r in ranked[:k] if r in relevant) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return sum(1 for r in relevant if r in ranked[:k]) / len(relevant)


def hit_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return float(any(r in relevant for r in ranked[:k]))


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(ranked, start=1):
        if r in relevant:
            return 1 / i
    return 0.0


@dataclass(frozen=True)
class EvalResult:
    name: str
    k: int
    precision: float
    recall: float
    hit_rate: float
    mrr: float
    misses: list[tuple[str, list[str], list[str]]]      # (question, what we got, what we wanted)

    def __str__(self) -> str:
        return (f"{self.name:<10} P@{self.k}={self.precision:.2f}  R@{self.k}={self.recall:.2f}  "
                f"Hit@{self.k}={self.hit_rate:.2f}  MRR={self.mrr:.2f}")


def evaluate(name: str, retrieve_fn: Callable[[str], list[str]], questions: list[Question], k: int = 3) -> EvalResult:
    """retrieve_fn takes a question and returns article ids, best first."""
    p = r = h = m = 0.0
    misses = []
    for question in questions:
        ranked, relevant = retrieve_fn(question.q)[:k], set(question.relevant)
        p += precision_at_k(ranked, relevant, k)
        r += recall_at_k(ranked, relevant, k)
        h += hit_at_k(ranked, relevant, k)
        m += reciprocal_rank(ranked, relevant)
        if not relevant & set(ranked):
            misses.append((question.q, ranked, question.relevant))
    n = len(questions)
    return EvalResult(name, k, p / n, r / n, h / n, m / n, misses)
