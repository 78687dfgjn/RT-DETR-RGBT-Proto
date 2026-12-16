from dataclasses import dataclass
from math import isfinite

@dataclass
class EarlyStop:
    patience: int
    best: float = -1.0
    best_epoch: int = 0
    waiting: int = 0

    def observe(self, score, epoch):
        if not isfinite(score):
            raise ValueError(f'Non-finite validation AP50 at epoch {epoch}')
        improved = not self.best_epoch or score > self.best
        if improved:
            self.best, self.best_epoch, self.waiting = (score, epoch, 0)
        else:
            self.waiting += 1
        return improved

    @property
    def stopped(self):
        return self.patience > 0 and self.waiting >= self.patience
