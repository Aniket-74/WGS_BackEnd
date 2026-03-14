"""
==============================================================================
  Database Engine & Session — SQLAlchemy 2.0
==============================================================================
  Creates the SQLite engine, session factory, declarative Base, and the
  FastAPI dependency `get_db()` for injecting DB sessions into routes.

  The database file is stored at:  backend/app/db/database.db
==============================================================================
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# ── Database path ────────────────────────────────────────────────────────

_DB_DIR = os.path.dirname(os.path.abspath(__file__))
_DB_FILE = os.path.join(_DB_DIR, "database.db")

SQLALCHEMY_DATABASE_URL = f"sqlite:///{_DB_FILE}"

# ── Engine ───────────────────────────────────────────────────────────────
#  connect_args={"check_same_thread": False} is required for SQLite
#  because FastAPI uses multiple threads but SQLite connections are
#  not thread-safe by default.

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,  # Set True for SQL query logging during debugging
)

# ── Session Factory ──────────────────────────────────────────────────────

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

# ── Declarative Base ─────────────────────────────────────────────────────

Base = declarative_base()


# ── FastAPI Dependency ───────────────────────────────────────────────────

def get_db():
    """
    Yield a SQLAlchemy session for a single request lifecycle.

    Usage in route:
        @router.get("/items")
        def get_items(db: Session = Depends(get_db)):
            ...

    The session is automatically closed after the request completes,
    even if an exception occurs.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Table Creation ───────────────────────────────────────────────────────

def init_db():
    """
    Create all tables defined by ORM models.

    This is idempotent — calling it multiple times on an existing
    database will not drop or recreate tables.
    """
    from app.db.models import WGSPrediction, Prediction, User, AuditLog  # noqa: F401
    Base.metadata.create_all(bind=engine)
