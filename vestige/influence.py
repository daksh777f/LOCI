# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Which memory caused this action? Measured by replay, not asked of a judge.

A retrieved memory is not necessarily a used one. :func:`influence` runs the
same decision again with each memory hidden and reports the memories without
which the robot would have acted differently. It also runs the unchanged
decision again: a policy that is not repeatable would make every difference
meaningless, so that is an error.

    seen = client.query(vector, limit=10)
    report = influence(lambda memories: policy(memories, goal), seen)
    report.action      # what the robot does
    report.causes      # the memories that changed it, by position in ``seen``
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

M = TypeVar("M")
A = TypeVar("A")


@dataclass(frozen=True)
class Influence(Generic[A]):
    """The outcome of one decision and of its replays.

    Attributes:
        action: The action with every memory present.
        without: ``without[i]`` is the action when memory ``i`` is hidden.
        blind: The action with no memory at all.
    """

    action: A
    without: tuple[A, ...]
    blind: A

    @property
    def causes(self) -> tuple[int, ...]:
        """Positions of the memories whose removal alone changes the action."""
        return tuple(i for i, other in enumerate(self.without) if other != self.action)

    @property
    def used_memory(self) -> bool:
        """Whether memory changed the action, alone or together.

        Two memories that say the same thing hide each other: removing either
        one changes nothing, so ``causes`` is empty although memory mattered.
        """
        return bool(self.causes) or self.blind != self.action


def influence(decide: Callable[[list[M]], A], memories: Sequence[M]) -> Influence[A]:
    """Replay *decide* with each memory hidden in turn.

    Args:
        decide: Maps a list of memories to an action that can be compared with
            ``==``. It must be repeatable and must not have side effects.
        memories: The memories the decision was based on.

    Raises:
        ValueError: If *decide* returns another action for the same memories.
    """
    everything = list(memories)
    action = decide(list(everything))
    if decide(list(everything)) != action:
        raise ValueError("the decision is not repeatable, so a replay cannot show a cause")
    without = tuple(decide(everything[:i] + everything[i + 1 :]) for i in range(len(everything)))
    return Influence(action, without, decide([]))
