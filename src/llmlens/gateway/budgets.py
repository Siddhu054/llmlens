"""Budgets (daily / monthly, soft + hard), rate limits, month-end forecast."""
from __future__ import annotations

import calendar
from datetime import UTC, datetime

from llmlens.gateway.auth import AppPolicy
from llmlens.gateway.kv import KV


class BudgetManager:
    def __init__(self, kv: KV, soft_ratio: float = 0.8):
        self.kv, self.soft_ratio = kv, soft_ratio

    @staticmethod
    def _keys(app_id: str, now: datetime | None = None) -> tuple[str, str]:
        n = now or datetime.now(UTC)
        return f"spend:{app_id}:{n:%Y-%m-%d}", f"spend:{app_id}:{n:%Y-%m}"

    async def spend(self, app_id: str) -> tuple[float, float]:
        d, m = self._keys(app_id)
        return float(await self.kv.get(d) or 0), float(await self.kv.get(m) or 0)

    async def add(self, app_id: str, usd: float) -> None:
        d, m = self._keys(app_id)
        await self.kv.incrby(d, usd, 2 * 86400)
        await self.kv.incrby(m, usd, 62 * 86400)

    async def check(self, app: AppPolicy) -> str:
        """Return ok | soft | hard."""
        day, month = await self.spend(app.app_id)
        state = "ok"
        for used, cap in ((day, app.daily_budget_usd), (month, app.monthly_budget_usd)):
            if cap is None:
                continue
            if used >= cap:
                return "hard"
            if used >= cap * self.soft_ratio:
                state = "soft"
        return state

    async def allow_request(self, app: AppPolicy) -> bool:
        """Token bucket: sustained rpm with a burst of 10 seconds' worth."""
        return await self.kv.take(f"rl:{app.app_id}", max(1.0, app.rpm / 6), app.rpm / 60)


def forecast_month_end(month_to_date: float, recent_daily: list[float], now: datetime | None = None) -> float:
    """Month-to-date plus mean recent daily spend for the remaining days."""
    n = now or datetime.now(UTC)
    left = calendar.monthrange(n.year, n.month)[1] - n.day
    rate = sum(recent_daily) / len(recent_daily) if recent_daily else 0.0
    return month_to_date + rate * left
