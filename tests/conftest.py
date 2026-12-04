import os

os.environ.setdefault("EMBEDDER", "hash")
os.environ["REDIS_URL"] = "memory://"
os.environ["DATABASE_URL"] = "sqlite://"
for _k in ("MODEL_STRONG", "MODEL_CHEAP", "MODEL_JUDGE"):
    os.environ[_k] = "mock/" + _k.split("_")[1].lower()

import httpx  # noqa: E402
import pytest  # noqa: E402

from llmlens.config import get_settings  # noqa: E402
from llmlens.gateway.app import build_pipeline  # noqa: E402
from llmlens.gateway.app import create_app as gateway_app  # noqa: E402
from llmlens.gateway.providers import MockProvider  # noqa: E402
from llmlens.ingest.store import SqlTraceStore, make_engine  # noqa: E402
from llmlens.sdk.tracing import CallbackExporter, init_tracing  # noqa: E402

_sink: list = [None]
init_tracing("tests", CallbackExporter(lambda s: _sink[0].write_spans(s) if _sink[0] else 0), sync=True)


@pytest.fixture
def store():
    st = SqlTraceStore(make_engine("sqlite://"), "redacted", create=True)
    _sink[0] = st
    yield st
    _sink[0] = None


@pytest.fixture
def mock():
    return MockProvider()


@pytest.fixture
def gateway(mock):
    from llmlens.gateway.providers import MultiProvider

    pl = build_pipeline(get_settings(), MultiProvider(mock))
    pl.provider.backoff_s = 0
    app = gateway_app(pl)
    app.state.mock = mock
    return app


@pytest.fixture
def http(gateway):
    return httpx.AsyncClient(transport=httpx.ASGITransport(gateway), base_url="http://gw")
