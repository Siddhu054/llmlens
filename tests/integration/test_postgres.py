"""The same store on a real PostgreSQL (TEST_POSTGRES_URL, or an embedded server if installed), via Alembic."""
import os

import pytest

from llmlens.config import ROOT
from llmlens.ingest.store import SqlTraceStore, make_engine


@pytest.fixture(scope="module")
def pg_url(tmp_path_factory):
    if url := os.environ.get("TEST_POSTGRES_URL"):
        yield url
        return
    pgs = pytest.importorskip("pixeltable_pgserver")
    srv = pgs.get_server(tmp_path_factory.mktemp("pg"))
    yield srv.get_uri().replace("postgresql://", "postgresql+psycopg://")
    srv.cleanup()


def test_migrations_and_store_on_postgres(pg_url, monkeypatch):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import inspect, text

    from llmlens.config import get_settings

    monkeypatch.setenv("DATABASE_URL", pg_url)
    get_settings.cache_clear()
    try:
        cfg = Config(str(ROOT / "alembic.ini"))
        cfg.set_main_option("script_location", str(ROOT / "migrations"))
        command.upgrade(cfg, "head")
        eng = make_engine(pg_url)
        from llmlens.ingest.models import Base

        have = set(inspect(eng).get_table_names())
        assert {t for t in Base.metadata.tables} <= have
        st = SqlTraceStore(eng, "redacted")
        a = {"gen_ai.response.model": "m", "llmlens.cost_usd": 0.5, "llmlens.prompt": "me@x.com", "gen_ai.usage.input_tokens": 3}
        sp = {"trace_id": "c" * 32, "span_id": "d" * 16, "name": "llm.generate", "kind": "llm", "start": 100.0, "end": 101.0, "app_id": "pg", "attrs": a}
        assert st.write_spans([sp]) == 1 and st.write_spans([sp]) == 0
        with eng.connect() as c:
            assert c.execute(text("select attrs->>'llmlens.prompt' from spans")).scalar() == "[EMAIL]"
        from llmlens.ingest.rollups import build_rollups

        assert build_rollups(st, 0, 200) == 1 and build_rollups(st, 0, 200) == 1
        assert st.delete_traces(["c" * 32]) == 1
        eng.dispose()
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()
