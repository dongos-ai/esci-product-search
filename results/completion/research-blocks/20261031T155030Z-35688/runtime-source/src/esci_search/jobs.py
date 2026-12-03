"""Time budgets for long jobs. Agent-written (2026-10-28).

Commands that can run longer than a tool call take --max-minutes, stop cleanly when it runs out,
and resume on the next call (docs/architecture.md, "GPU and long jobs"). They print PARTIAL when
they stop early and DONE when the work is complete.
"""

from __future__ import annotations

import time


class Budget:
    def __init__(self, max_minutes: float | None):
        self.deadline = None if max_minutes is None else time.monotonic() + max_minutes * 60

    def expired(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline

    def remaining_s(self) -> float:
        return float("inf") if self.deadline is None else max(0.0, self.deadline - time.monotonic())


def report(done: bool, detail: str = "") -> int:
    """Print the status line callers loop on, and return exit code 0 either way."""
    print(("DONE" if done else "PARTIAL") + (f" {detail}" if detail else ""), flush=True)
    return 0


def time_budget_callback(budget: Budget):
    """A transformers TrainerCallback that saves a checkpoint and stops when the budget runs out.

    Resume with trainer.train(resume_from_checkpoint=True); the Trainer restores the optimizer,
    scheduler, RNG state and data position.
    """
    from transformers import TrainerCallback

    class TimeBudgetCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if budget.expired():
                control.should_save = True
                control.should_training_stop = True
            return control

    return TimeBudgetCallback()
