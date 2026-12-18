"""Custom SQLAlchemy column types supporting pgvector on PostgreSQL and JSON fallback on SQLite."""

from __future__ import annotations

from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import Float
from sqlalchemy.types import JSON, TypeDecorator


class EmbeddingVector(TypeDecorator):
    """Stores embeddings as native pgvector `VECTOR(dim)` on PostgreSQL and JSON list on SQLite.

    Exposes pgvector distance operators (`cosine_distance`, `l2_distance`, `max_inner_product`, `l1_distance`)
    so SQLAlchemy ORM queries can use `DocumentChunk.embedding.cosine_distance(vec)` natively on PostgreSQL.
    """

    impl = JSON
    cache_ok = True

    class comparator_factory(TypeDecorator.Comparator):
        def l2_distance(self, other: Any) -> Any:
            return self.op("<->", return_type=Float)(other)

        def max_inner_product(self, other: Any) -> Any:
            return self.op("<#>", return_type=Float)(other)

        def cosine_distance(self, other: Any) -> Any:
            return self.op("<=>", return_type=Float)(other)

        def l1_distance(self, other: Any) -> Any:
            return self.op("<+>", return_type=Float)(other)

    def __init__(self, dim: int = 384) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect: Any) -> Any:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        if value is None:
            return None
        return [float(x) for x in value]

    def process_result_value(self, value: Any, dialect: Any) -> list[float] | None:
        if value is None:
            return None
        if isinstance(value, list):
            return [float(x) for x in value]
        return [float(x) for x in list(value)]
