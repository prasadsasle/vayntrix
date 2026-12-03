"""Per-job context: token budget, call counter, trace logging."""
import time
from dataclasses import dataclass, field

from . import config, db


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class RunCtx:
    job_id: str
    cap: int = config.MAX_TOKENS_PER_JOB
    tokens: int = 0
    calls: int = 0
    t0: float = field(default_factory=time.time)

    def log(self, agent: str, etype: str, payload) -> None:
        db.log_event(self.job_id, agent, etype, payload)

    def add_tokens(self, n: int) -> None:
        self.tokens += int(n or 0)
        self.calls += 1
        if self.tokens > self.cap:
            raise BudgetExceeded(f"token budget of {self.cap} exceeded for this task")

    @property
    def seconds(self) -> float:
        return round(time.time() - self.t0, 2)
