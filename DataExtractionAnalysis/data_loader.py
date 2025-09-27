from __future__ import annotations
from sqlalchemy import create_engine, text
import pandas as pd
from typing import Optional, Any

class DBConnector:
    """Creates SQLAlchemy engines for Postgres/Neon connections."""
    def __init__(self, conn_str: Optional[str] = None):
        self.conn_str = conn_str
        self._engine = None

    def engine(self):
        if self._engine is None:
            if not self.conn_str:
                raise ValueError("No connection string provided.")
            self._engine = create_engine(self.conn_str, pool_pre_ping=True)
        return self._engine

    def ping(self) -> str:
        with self.engine().connect() as conn:
            return conn.scalar(text("SELECT version();"))

class DataLoader:
    """Loads data from CSV or DB."""
    def from_csv(self, path) -> pd.DataFrame:
        return pd.read_csv(path)

    def from_db(self, engine: Any, sql: str) -> pd.DataFrame:
        with engine.connect() as conn:
            return pd.read_sql(sql, conn)

    def inspect_table(self, engine: Any, table: str, schema: str = "public") -> pd.DataFrame:
        sql = f"""
        SELECT column_name, data_type
        FROM information_schema.columns
        WHERE table_schema='{schema}' AND table_name='{table}'
        ORDER BY ordinal_position;
        """
        return self.from_db(engine, sql)
