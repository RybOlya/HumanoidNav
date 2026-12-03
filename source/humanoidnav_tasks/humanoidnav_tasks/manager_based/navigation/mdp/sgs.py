"""Success-guided sampling (SGS) of training routes, after Zhang et al., CoRL 2026 (arXiv:2610.12465).

A fixed bank of ``n`` task configurations (rows) keeps the last ``history`` outcomes of each. Rows are
drawn from ``softmax(log w / temperature)`` with the Beta-shaped kernel

    w = (p + eps)^(kappa t) (1 - p + eps)^(kappa (1 - t)),   floored at eps,

which peaks at the target success rate ``t``. Rows with fewer than ``min_visits`` outcomes count as
``p = t``, so new rows are tried first and the start of training is uniform.
"""

from __future__ import annotations

import torch


class SuccessSampler:
    def __init__(self, n: int, history: int = 12, target: float = 0.5, kappa: float = 5.0, eps: float = 1e-3,
                 temperature: float = 2.0, min_visits: int = 2, device="cpu"):
        self.n, self.history, self.target, self.kappa = n, history, target, kappa
        self.eps, self.temperature, self.min_visits = eps, max(temperature, 1.0), min_visits
        self.device = torch.device(device)
        self.outcomes = torch.zeros(n, history, dtype=torch.bool, device=self.device)
        self.count = torch.zeros(n, dtype=torch.long, device=self.device)       # outcomes recorded since (re)set
        self.visits = torch.zeros(n, dtype=torch.long, device=self.device)      # episodes started

    def success_rate(self) -> torch.Tensor:
        """Mean of each row's stored outcomes; ``target`` while fewer than ``min_visits`` are stored."""
        k = self.count.clamp(max=self.history)
        p = self.outcomes.float().sum(1) / k.clamp_min(1)
        return torch.where(k >= self.min_visits, p, torch.full_like(p, self.target))

    def probabilities(self) -> torch.Tensor:
        p, t, e = self.success_rate(), self.target, self.eps
        w = ((p + e) ** (self.kappa * t) * (1 - p + e) ** (self.kappa * (1 - t))).clamp_min(e)
        return torch.softmax(torch.log(w + e) / self.temperature, dim=0)

    def sample(self, k: int, generator: torch.Generator | None = None) -> torch.Tensor:
        rows = torch.multinomial(self.probabilities(), k, replacement=True, generator=generator)
        self.visits.index_add_(0, rows, torch.ones_like(rows))
        return rows

    def record(self, rows: torch.Tensor, success: torch.Tensor) -> None:
        """Appends outcomes; a row finishing several episodes in one call writes them in order."""
        rows, success = rows.flatten().long().to(self.device), success.flatten().bool().to(self.device)
        if rows.numel() == 0:
            return
        order = torch.argsort(rows, stable=True)
        rows, success = rows[order], success[order]
        first = torch.ones_like(rows, dtype=torch.bool)
        first[1:] = rows[1:] != rows[:-1]
        idx = torch.arange(len(rows), device=self.device)
        start = torch.cummax(torch.where(first, idx, torch.zeros_like(idx)), dim=0).values
        rank = idx - start
        self.outcomes[rows, (self.count[rows] + rank) % self.history] = success
        self.count.index_add_(0, rows, torch.ones_like(rows))

    def reset_rows(self, rows: torch.Tensor) -> None:
        self.outcomes[rows] = False
        self.count[rows] = 0
        self.visits[rows] = 0

    def stats(self) -> dict[str, float]:
        p = self.success_rate()
        seen = self.count >= self.min_visits
        prob = self.probabilities()
        ps = p[seen]
        return {
            "seen_frac": float(seen.float().mean()),
            "mean_success": float(ps.mean()) if len(ps) else 0.0,
            "solved_frac": float((ps >= 0.9).float().mean()) if len(ps) else 0.0,
            "unsolved_frac": float((ps <= 0.1).float().mean()) if len(ps) else 0.0,
            "frontier_frac": float(((ps > 0.1) & (ps < 0.9)).float().mean()) if len(ps) else 0.0,
            # effective number of rows being sampled, as a share of the bank
            "effective_frac": float(1.0 / (prob ** 2).sum() / self.n),
        }
