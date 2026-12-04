from alembic import context

from llmlens.ingest.models import Base
from llmlens.ingest.store import make_engine

with make_engine().connect() as conn:
    context.configure(connection=conn, target_metadata=Base.metadata, render_as_batch=conn.dialect.name == "sqlite")
    with context.begin_transaction():
        context.run_migrations()
