from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, Field


class Category(StrEnum):                  # only these four values are allowed
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    OTHER = "other"


class Ticket(BaseModel):                  # a customer message
    id: int
    text: str = Field(min_length=1, max_length=5000)


class Classification(BaseModel):          # what we ask the LLM to return
    category: Category
    confidence: float = Field(ge=0, le=1) # ge = "greater or equal", le = "less or equal"
    reason: str


@dataclass(frozen=True)                   # what OUR client returns: we make it, so a dataclass is fine
class LLMResponse:
    text: str
    model: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    request_id: str | None = None
