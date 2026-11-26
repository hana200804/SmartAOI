"""Database initialization and transaction-scoped sessions."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from sqlite3 import Connection, sqlite_version_info
from threading import Lock
from typing import Any

from sqlalchemy import Engine, MetaData, create_engine, event, select
from sqlalchemy.engine import Connection as SAConnection
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.schema import CreateTable, DropTable

from core.errors import DatabaseError
from database.models import Base, DefectRecord, Inspection, SchemaVersion

_SCHEMA_VERSION = 2


def as_utc(value: datetime) -> datetime:
    """Restore the UTC zone on values read from SQLite and normalize aware times."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


@dataclass
class Database:
    engine: Engine
    _sessions: sessionmaker[Session] = field(repr=False)
    _connection_guard: AbstractContextManager[Any] = field(default_factory=nullcontext, repr=False)

    @contextmanager
    def session(self) -> Iterator[Session]:
        try:
            with self._connection_guard, self._sessions.begin() as session:
                yield session
        except (SQLAlchemyError, OSError) as exc:
            raise DatabaseError(f"Database operation failed: {exc}") from exc

    def close(self) -> None:
        self.engine.dispose()


def _configure_sqlite(connection: Connection, _record: object) -> None:
    connection.isolation_level = None
    cursor = connection.cursor()
    try:
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


def _rebuild_sqlite_measurement_tables(connection: SAConnection) -> None:
    metadata = MetaData()
    Inspection.__table__.to_metadata(metadata)
    for table in (Inspection.__table__, DefectRecord.__table__):
        definitions = (
            connection.exec_driver_sql(
                "SELECT sql FROM sqlite_schema WHERE tbl_name = ? AND type IN ('index', 'trigger') AND sql IS NOT NULL",
                (table.name,),
            )
            .scalars()
            .all()
        )
        temporary = table.to_metadata(metadata, name=f"_v2_{table.name}")
        connection.execute(CreateTable(temporary))
        connection.execute(temporary.insert().from_select(list(table.c.keys()), select(*table.c)))
        connection.execute(DropTable(table))
        connection.exec_driver_sql(f"ALTER TABLE {temporary.name} RENAME TO {table.name}")
        for definition in definitions:
            connection.exec_driver_sql(definition)
    if connection.exec_driver_sql("PRAGMA foreign_key_check").first() is not None:
        raise DatabaseError("Schema upgrade detected a foreign key violation")


def _initialize_schema(engine: Engine, sqlite: bool) -> None:
    legacy_sqlite = sqlite and sqlite_version_info < (3, 53, 0)
    with engine.connect() as connection:
        driver = connection.connection.driver_connection
        if sqlite:
            connection.execution_options(sqlite_schema_write=True)
        try:
            if legacy_sqlite:
                driver.execute("PRAGMA foreign_keys=OFF")
                driver.execute("PRAGMA legacy_alter_table=ON")
            with connection.begin():
                Base.metadata.create_all(connection)
                versions = SchemaVersion.__table__
                version_row = versions.c.id == 1
                version = connection.scalar(select(versions.c.version).where(version_row))
                if version is None:
                    connection.execute(versions.insert().values(id=1, version=_SCHEMA_VERSION))
                elif version == 1:
                    if legacy_sqlite:
                        _rebuild_sqlite_measurement_tables(connection)
                    else:
                        connection.exec_driver_sql(
                            "ALTER TABLE inspections ALTER COLUMN total_ms DROP NOT NULL"
                        )
                        connection.exec_driver_sql(
                            "ALTER TABLE defects ALTER COLUMN confidence DROP NOT NULL"
                        )
                    connection.execute(versions.update().where(version_row).values(version=_SCHEMA_VERSION))
                elif version != _SCHEMA_VERSION:
                    raise DatabaseError(f"Unsupported schema version: {version}")
        finally:
            if legacy_sqlite:
                driver.execute("PRAGMA legacy_alter_table=OFF")
                driver.execute("PRAGMA foreign_keys=ON")


def create_db(url: str) -> Database:
    engine: Engine | None = None
    try:
        db_url = make_url(url)
        sqlite = db_url.get_backend_name() == "sqlite"
        memory = sqlite and db_url.database in (None, "", ":memory:")
        options: dict[str, Any] = {}
        if sqlite:
            options["connect_args"] = {"check_same_thread": False}
            if memory:
                options["poolclass"] = StaticPool
            elif db_url.database and db_url.query.get("uri") != "true":
                Path(db_url.database).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(db_url, **options)
        if sqlite:
            event.listen(engine, "connect", _configure_sqlite)
            event.listen(engine, "begin", _begin_sqlite)

        _initialize_schema(engine, sqlite)
        return Database(engine, sessionmaker(engine), Lock() if memory else nullcontext())
    except (SQLAlchemyError, OSError, ImportError, DatabaseError) as exc:
        if engine is not None:
            engine.dispose()
        raise DatabaseError(f"Cannot initialize the database: {exc}") from exc


def _begin_sqlite(connection: SAConnection) -> None:
    # The SQLite driver otherwise omits BEGIN for read-only transactions.
    connection.exec_driver_sql(
        "BEGIN IMMEDIATE" if connection.get_execution_options().get("sqlite_schema_write") else "BEGIN"
    )
