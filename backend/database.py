"""SQLite database engine, session factory, and schema initialization helpers."""

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from backend.config import DATABASE_URL, DATA_DIR, UPLOADS_DIR


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


def _ensure_storage_dirs() -> None:
    """Create runtime data and media upload directories if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


_ensure_storage_dirs()

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)


@event.listens_for(engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
    """Ensure SQLite enforces foreign key constraints on every connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _migrate_reports_columns() -> None:
    """Ensure existing SQLite databases gain any new v2 columns without data loss."""
    expected_columns = {
        "last_observed_at": "DATETIME",
        "damage_type": "VARCHAR(32) NOT NULL DEFAULT 'none'",
        "confidence": "FLOAT NOT NULL DEFAULT 0.0",
        "gps_accuracy_m": "FLOAT",
        "location_status": "VARCHAR(32) NOT NULL DEFAULT 'awaiting_location'",
        "status": "VARCHAR(32) NOT NULL DEFAULT 'Pending Review'",
        "source": "VARCHAR(32) NOT NULL DEFAULT 'manual_upload'",
        "observation_count": "INTEGER NOT NULL DEFAULT 1",
        "track_key": "VARCHAR(128)",
    }

    with engine.begin() as conn:
        rows = conn.execute(text("PRAGMA table_info(reports)")).fetchall()
        if not rows:
            return
        existing = {row[1] for row in rows}
        for col_name, col_ddl in expected_columns.items():
            if col_name not in existing:
                conn.execute(text(f"ALTER TABLE reports ADD COLUMN {col_name} {col_ddl}"))


def init_db() -> None:
    """Create all database tables and run lightweight column migrations."""
    _ensure_storage_dirs()
    import backend.models  # noqa: F401  Ensure ORM models are registered on Base.metadata

    Base.metadata.create_all(bind=engine)
    _migrate_reports_columns()


def get_db():
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
