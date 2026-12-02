"""Generate tokens for one request or for a fixed group of requests."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from operator import index
from typing import TYPE_CHECKING

from kv_cache import SequenceCache

if TYPE_CHECKING:
    from model import PagedQwen2


@dataclass(frozen=True)
class GenerationRequest:
    """Store the tokenized prompt and the rules for stopping."""

    prompt_ids: tuple[int, ...]
    max_new_tokens: int
    stop_token_ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.prompt_ids or any(token < 0 for token in self.prompt_ids):
            raise ValueError("Prompt must contain nonnegative token IDs")
        if self.max_new_tokens < 0:
            raise ValueError("Maximum number of new tokens must be nonnegative")
        if self.stop_token_ids is not None and any(token < 0 for token in self.stop_token_ids):
            raise ValueError("Stop token IDs must be nonnegative")


@dataclass
class SequenceState:
    """Track one request's generated tokens and cache."""

    request: GenerationRequest
    cache: SequenceCache
    stop_token_ids: tuple[int, ...]
    generated_ids: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class BatchStepInput:
    """Keep the input token, position, and cache in the same row order."""

    token_ids: tuple[int, ...]
    positions: tuple[int, ...]
    caches: tuple[SequenceCache, ...]


def make_request(
    prompt_ids: Iterable[int],
    *,
    max_new_tokens: int,
    stop_token_ids: Iterable[int] | None = None,
) -> GenerationRequest:
    """Build a request. Use the model's end tokens when stop_token_ids is None."""
    return GenerationRequest(
        tuple(map(index, prompt_ids)),
        index(max_new_tokens),
        None if stop_token_ids is None else tuple(map(index, stop_token_ids)),
    )


def init_sequence_state(model: PagedQwen2, request: GenerationRequest) -> SequenceState:
    """Create a cache and select the first token from the prefill scores."""
    stop_ids = request.stop_token_ids
    if stop_ids is None:
        stop_ids = model.stop_token_ids
    state = SequenceState(request, model.pool.new_sequence(), stop_ids)
    if request.max_new_tokens:
        try:
            scores = model.prefill(request.prompt_ids, state.cache)
            state.generated_ids.append(scores.argmax().item())
        except BaseException:
            state.cache.release()
            raise
    return state


def is_sequence_done(state: SequenceState) -> bool:
    """Return True when the token limit or a stop token ends the request."""
    tokens = state.generated_ids
    return len(tokens) >= state.request.max_new_tokens or (
        bool(tokens) and tokens[-1] in state.stop_token_ids
    )


def build_batch_step_input(states: Sequence[SequenceState]) -> BatchStepInput:
    """Build inputs for unfinished states that each have a pending token."""
    caches = tuple(state.cache for state in states)
    if len({id(cache) for cache in caches}) != len(caches):
        raise ValueError("Each batch row must use a different sequence cache")
    if any(is_sequence_done(state) or not state.generated_ids for state in states):
        raise ValueError("Each batch row needs an unfinished sequence with a pending token")
    return BatchStepInput(
        tuple(state.generated_ids[-1] for state in states),
        tuple(cache.get_seq_length() for cache in caches),
        caches,
    )


def batched_decode_step(model: PagedQwen2, states: Sequence[SequenceState]) -> tuple[int, ...]:
    """Run one model step and record one new token for each active row."""
    if not states:
        return ()
    inputs = build_batch_step_input(states)
    scores = model.decode_batch(inputs.token_ids, inputs.positions, inputs.caches)
    tokens = tuple(scores.argmax(dim=-1).tolist())
    for state, token in zip(states, tokens, strict=True):
        state.generated_ids.append(token)
    return tokens


def sequence_decode_step(model: PagedQwen2, state: SequenceState) -> int:
    """Advance one unfinished sequence and return its new token."""
    return batched_decode_step(model, (state,))[0]


def generate_single_sequence(model: PagedQwen2, request: GenerationRequest) -> list[int]:
    """Generate the requested tokens and release the sequence cache."""
    state = init_sequence_state(model, request)
    try:
        while not is_sequence_done(state):
            sequence_decode_step(model, state)
        return state.generated_ids
    finally:
        state.cache.release()


def static_batch_generate(
    model: PagedQwen2, requests: Iterable[GenerationRequest]
) -> list[list[int]]:
    """Generate for a fixed group and return token lists in request order."""
    requests = tuple(requests)
    model.check_prefill_capacity(
        tuple(len(request.prompt_ids) for request in requests if request.max_new_tokens)
    )
    states = []
    try:
        for request in requests:
            state = init_sequence_state(model, request)
            states.append(state)
            if is_sequence_done(state):
                state.cache.release()

        active = [state for state in states if not is_sequence_done(state)]
        while active:
            batched_decode_step(model, active)
            remaining = []
            for state in active:
                if is_sequence_done(state):
                    state.cache.release()
                else:
                    remaining.append(state)
            active = remaining

        return [state.generated_ids for state in states]
    finally:
        for state in states:
            state.cache.release()
