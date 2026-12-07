"""Position debiasing via random shuffling and multi-permutation consistency voting."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import TypeVar

from pydantic import BaseModel, Field

from tool_governance.core.router.anonymizer import AnonymizedToolView, ToolAnonymizer
from tool_governance.models.tool import RegisteredTool

T = TypeVar("T")

ToolSelectorFn = Callable[[list[AnonymizedToolView]], Awaitable[str]]


class ConsistencyVoteResult(BaseModel):
    """Aggregated result of multi-permutation consistency voting."""

    selected_tool_id: str | None = Field(default=None)
    vote_counts: dict[str, int] = Field(default_factory=dict)
    total_votes: int = Field(default=0, ge=0)
    agreement_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    per_round_selections: list[str] = Field(default_factory=list)


class PositionDebiaser:
    """Eliminates positional preference bias via random shuffling and permutation voting."""

    @staticmethod
    def shuffle_candidates(
        candidates: list[T], *, rng: random.Random | None = None
    ) -> list[T]:
        """Return a randomly shuffled copy of candidates."""
        items = list(candidates)
        if len(items) <= 1:
            return items
        effective_rng = rng or random.Random()
        effective_rng.shuffle(items)
        return items

    @staticmethod
    def generate_permutations(
        candidates: list[RegisteredTool],
        num_votes: int,
        *,
        rng: random.Random | None = None,
    ) -> list[list[RegisteredTool]]:
        """Generate `num_votes` orderings, preferring distinct permutations when feasible."""
        if not candidates or num_votes <= 0:
            return []
        if len(candidates) == 1:
            return [list(candidates) for _ in range(num_votes)]

        effective_rng = rng or random.Random()
        perms: list[list[RegisteredTool]] = []
        seen_orders: set[tuple[str, ...]] = set()

        for _ in range(num_votes):
            chosen: list[RegisteredTool] = list(candidates)
            for _attempt in range(16):
                trial = list(candidates)
                effective_rng.shuffle(trial)
                key = tuple(t.tool_id for t in trial)
                chosen = trial
                if key not in seen_orders:
                    seen_orders.add(key)
                    break
            perms.append(chosen)
        return perms

    async def vote_across_permutations(
        self,
        *,
        candidates: list[RegisteredTool],
        anonymizer: ToolAnonymizer,
        selector: ToolSelectorFn,
        num_votes: int = 3,
        rng: random.Random | None = None,
    ) -> ConsistencyVoteResult:
        """Run `num_votes` shuffled+re-anonymized selection rounds and take majority vote."""
        if not candidates:
            return ConsistencyVoteResult()

        effective_rng = rng or random.Random()
        permutations = self.generate_permutations(candidates, num_votes, rng=effective_rng)

        counts: Counter[str] = Counter()
        per_round: list[str] = []

        for perm in permutations:
            # Fresh alias map per round removes both position bias and alias-letter bias
            views, round_map = anonymizer.anonymize_tools(perm, alias_map=None, rng=effective_rng)
            chosen_alias = await selector(views)
            real_id = round_map.resolve_real(chosen_alias)
            if real_id is not None:
                counts[real_id] += 1
                per_round.append(real_id)

        if not counts:
            return ConsistencyVoteResult(total_votes=len(permutations))

        # Deterministic tie-breaking by vote count desc, then first-seen order
        best_tool_id, best_count = counts.most_common(1)[0]
        total_valid = len(per_round)
        return ConsistencyVoteResult(
            selected_tool_id=best_tool_id,
            vote_counts=dict(counts),
            total_votes=total_valid,
            agreement_ratio=best_count / total_valid if total_valid > 0 else 0.0,
            per_round_selections=per_round,
        )
