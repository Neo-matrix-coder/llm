from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """
    Judge adapter entry point.

    Returns a fresh engine instance for the given variant.
    - "optimized": Full optimized engine (Phase 3+ features)
    - "ablation": Optimized engine with the single highest-impact mechanism disabled

    Phase 2: Both variants use ModularEngine with all flags False for exact baseline parity.
    """
    from engine.engine import make_engine as _make_engine
    return _make_engine(context, variant)