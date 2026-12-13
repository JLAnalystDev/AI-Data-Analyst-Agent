from __future__ import annotations

import os
import shutil
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from .models import Base, DEFAULT_TENANT_ID, DatasetRecord

DEFAULT_DATABASE_URL = "sqlite:///data/analysis_history.db"

_OWNERSHIP_TABLES = ("analyses", "datasets", "analysis_runs", "reports", "jobs")


def resolve_database_url(database_url: Optional[str] = None) -> str:
    """Return a configured database URL with an SQLite fallback for local development.

    Priority: explicit argument, ``DATABASE_URL`` env var, or the default
    ``sqlite:///data/analysis_history.db`` path. PostgreSQL deployments supply
    ``DATABASE_URL`` (e.g. ``postgresql+psycopg://user:pass@host/db``).
    """
    if database_url:
        return database_url
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url
    return DEFAULT_DATABASE_URL


def _handle_sqlite_connect(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()


class Database:
    """Thin SQLAlchemy engine/session wrapper sharing one connection pool."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = resolve_database_url(database_url)

        connect_args: dict = {}
        pool_args: dict = {}
        if self.database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
            connect_args["timeout"] = 30.0
            if ":memory:" in self.database_url:
                pool_args["poolclass"] = StaticPool

        self.engine: Engine = create_engine(self.database_url, future=True, connect_args=connect_args, **pool_args)
        if self.database_url.startswith("sqlite"):
            _handle_sqlite_connect(self.engine)
        self._session_factory = sessionmaker(
            bind=self.engine, autoflush=False, expire_on_commit=False, future=True
        )

    def create_all(self) -> None:
        Base.metadata.create_all(self.engine)
        _migrate_ownership_columns(self.engine)
        _migrate_datasets_pk(self.engine)

    def session(self) -> Session:
        return self._session_factory()

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


def _migrate_ownership_columns(engine: Engine) -> None:
    """Add Phase 19 ownership columns to tables created before tenancy.

    ``create_all`` never alters existing tables, so databases built by earlier
    phases must be extended in place rather than rebuilt. New columns are
    optional VARCHARs so legacy rows stay intact; existing rows are backfilled
    into the default tenant so they remain visible to the local/legacy admin.
    """
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as connection:
        for table in _OWNERSHIP_TABLES:
            if table not in existing_tables:
                continue
            columns = {column["name"] for column in inspector.get_columns(table)}
            if "created_by" not in columns:
                connection.execute(text(f'ALTER TABLE {table} ADD COLUMN created_by VARCHAR(64)'))
            if "tenant_id" not in columns:
                connection.execute(text(f'ALTER TABLE {table} ADD COLUMN tenant_id VARCHAR(64)'))
                connection.execute(
                    text(f"UPDATE {table} SET tenant_id = :tenant WHERE tenant_id IS NULL OR tenant_id = ''"),
                    {"tenant": DEFAULT_TENANT_ID},
                )


def _backup_sqlite_file(engine: Engine) -> Optional[Path]:
    """Copy the SQLite database file aside before a destructive migration."""
    if engine.dialect.name != "sqlite":
        return None
    db_path = make_url(engine.url).database
    if not db_path or db_path == ":memory:":
        return None
    src = Path(db_path)
    if not src.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = src.with_name(f"{src.name}.bak-{stamp}")
    shutil.copy2(src, backup)
    return backup


def _migrate_datasets_pk(engine: Engine) -> None:
    """Rebuild ``datasets`` with composite PK ``(tenant_id, dataset_id)``.

    The original table keyed rows by the dataset fingerprint alone, so two
    organizations uploading identical content overwrote each other's row.
    SQLite cannot alter a primary key in place, so the table is renamed,
    recreated from the current model, and repopulated inside one transaction.
    A timestamped backup of the database file is written first; non-SQLite
    backends are skipped (their schema is managed externally).
    """
    if engine.dialect.name != "sqlite":
        return
    inspector = inspect(engine)
    if "datasets" not in inspector.get_table_names():
        return
    pk = inspector.get_pk_constraint("datasets")
    if "tenant_id" in (pk.get("constrained_columns") or []):
        return

    backup = _backup_sqlite_file(engine)
    columns = [column.name for column in DatasetRecord.__table__.columns]
    column_list = ", ".join(f'"{name}"' for name in columns)
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE datasets RENAME TO datasets__pre_pk"))
        DatasetRecord.__table__.create(connection)
        connection.execute(
            text(f"INSERT INTO datasets ({column_list}) SELECT {column_list} FROM datasets__pre_pk")
        )
        connection.execute(text("DROP TABLE datasets__pre_pk"))
    if backup is not None:
        import logging

        logging.getLogger(__name__).info("datasets PK migrated; backup at %s", backup)


_default: Optional[Database] = None


def get_database(database_url: Optional[str] = None) -> Database:
    """Return a shared :class:`Database`, creating it from the URL on first use."""
    global _default
    if database_url:
        return Database(database_url)
    if _default is None:
        _default = Database()
    return _default


def create_all(database_url: Optional[str] = None) -> None:
    get_database(database_url).create_all()