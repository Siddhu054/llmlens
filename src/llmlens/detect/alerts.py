"""Alert rules, dedup, cooldown and notifiers."""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import select

from llmlens.config import load_yaml
from llmlens.ingest.models import Alert
from llmlens.ingest.store import SqlTraceStore
from llmlens.interfaces import Notifier

log = logging.getLogger("llmlens.alerts")


class LogNotifier:
    def notify(self, alert: dict[str, Any]) -> None:
        log.warning("ALERT %s app=%s severity=%s %s", alert["type"], alert["app_id"], alert["severity"],
                    alert["evidence"].get("detail", ""))


class DbNotifier:
    """Slack-compatible payload simulated by a table row."""

    def __init__(self, store: SqlTraceStore):
        self.store = store

    def notify(self, alert: dict[str, Any]) -> None:
        with self.store.session.begin() as db:
            db.add(Alert(**alert))


class WebhookNotifier:
    def __init__(self, url: str):
        self.url = url

    def notify(self, alert: dict[str, Any]) -> None:
        import httpx

        try:
            httpx.post(self.url, json={"text": f"[{alert['severity']}] {alert['type']} on {alert['app_id']}", "alert": alert}, timeout=3)
        except httpx.HTTPError as e:
            log.warning("webhook failed: %s", type(e).__name__)


class EmailNotifier:
    """Stub: records what would be sent."""

    def __init__(self) -> None:
        self.outbox: list[dict[str, Any]] = []

    def notify(self, alert: dict[str, Any]) -> None:
        self.outbox.append(alert)


def load_rules() -> dict[str, Any]:
    return load_yaml("alerts.yaml")


class AlertManager:
    """Within the cooldown a repeat only increments the open alert's count."""

    def __init__(self, store: SqlTraceStore, notifiers: list[Notifier]):
        self.store, self.notifiers = store, notifiers
        self.last: dict[str, float] = {}

    def fire(self, rule: dict[str, Any], app_id: str, ts: float, evidence: dict[str, Any]) -> bool:
        key = f"{rule['name']}:{app_id}"
        prev = self.last.get(key)
        if prev is not None and ts - prev < rule.get("cooldown_s", 1800):
            with self.store.session.begin() as db:
                a = db.scalars(select(Alert).where(Alert.dedup_key == key).order_by(Alert.id.desc())).first()
                if a:
                    a.count += 1
            return False
        self.last[key] = ts
        alert = {"type": rule["name"], "app_id": app_id, "severity": rule["severity"], "window": "60s",
                 "evidence": evidence, "status": "open", "dedup_key": key, "ts": ts}
        for n in self.notifiers:
            n.notify(alert)
        return True
