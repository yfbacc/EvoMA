"""Build a deterministic rollout schedule without curriculum."""

from __future__ import annotations

import random
from collections.abc import Sequence

from training.writer.data.sampler import (  # noqa: F401,E501
    ScheduledBatch,
    build_rollout_schedule,
)


def extend_rollout_candidates(
    base_indices: Sequence[int], *, dataset_size: int, capacity: int,
    seed: int, step: int,
) -> tuple[int, ...]:
    """Keep the first 128 scheduled candidates and append deterministic overflow.

    The overflow is used only when the original candidate block cannot fill
    B16 with mixed N=8 groups. It changes neither the order nor membership of
    the original block. Every remaining prompt is used once before a further
    deterministic permutation may repeat prompts with fresh stochastic N=8
    rollouts. Repetition is therefore a last-resort search-budget extension,
    not a change to the accepted-group rule.
    """

    base = tuple(int(index) for index in base_indices)
    if len(set(base)) != len(base) or any(
        not 0 <= index < dataset_size for index in base
    ):
        raise ValueError("invalid base rollout candidate block")
    if capacity < len(base):
        raise ValueError("candidate capacity must be at least the base block")
    if capacity == len(base):
        return base
    remaining = [index for index in range(dataset_size) if index not in set(base)]
    random.Random(seed * 1_000_003 + step * 9_176 + 21).shuffle(remaining)
    result = list(base) + remaining
    cycle = 1
    while len(result) < capacity:
        repeated = list(range(dataset_size))
        random.Random(
            seed * 1_000_003 + step * 9_176 + 21 + cycle * 104_729
        ).shuffle(repeated)
        result.extend(repeated)
        cycle += 1
    return tuple(result[:capacity])
