"""Deterministic epoch-cycling prompt sampler."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class ScheduledBatch:
    step: int
    indices: tuple[int, ...]
    epoch_positions: tuple[float, ...]


def build_rollout_schedule(
    *, dataset_size: int, batch_size: int, steps: int, seed: int
) -> list[ScheduledBatch]:
    """Visit shuffled epochs continuously without duplicating a row in a batch."""

    if dataset_size < batch_size or min(dataset_size, batch_size, steps) <= 0:
        raise ValueError("dataset_size >= batch_size and positive sizes are required")
    rng = random.Random(seed)
    epoch = -1
    cursor = 0
    order: list[int] = []
    consumed = 0

    def next_epoch() -> None:
        nonlocal epoch, cursor, order
        epoch += 1
        order = list(range(dataset_size))
        rng.shuffle(order)
        cursor = 0

    next_epoch()
    schedule: list[ScheduledBatch] = []
    for step in range(1, steps + 1):
        batch: list[int] = []
        positions: list[float] = []
        while len(batch) < batch_size:
            if cursor >= dataset_size:
                next_epoch()
            if order[cursor] in batch:
                replacement = next(
                    (
                        index
                        for index in range(cursor + 1, dataset_size)
                        if order[index] not in batch
                    ),
                    None,
                )
                if replacement is None:
                    next_epoch()
                    continue
                order[cursor], order[replacement] = order[replacement], order[cursor]
            batch.append(order[cursor])
            positions.append(consumed / dataset_size)
            cursor += 1
            consumed += 1
        schedule.append(
            ScheduledBatch(
                step=step,
                indices=tuple(batch),
                epoch_positions=tuple(positions),
            )
        )
    return schedule
