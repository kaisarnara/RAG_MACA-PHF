from __future__ import annotations

from typing import Optional

from pydantic import BaseModel

KNOWLEDGE_SCHEMA_VERSION = "1.0"


class PackConfig(BaseModel):
    name: str
    title: str
    language: str = "en"
    source_files: list[str]
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    chunk_target_words: int = 140
    chunk_overlap_sentences: int = 1
    is_demo: bool = False
    page_offset: int = 0
    embed_with_section: bool = True
    content_first_page: int = 1
    content_last_page: int = 10**6


class Block(BaseModel):
    """Satu blok teks hasil parsing (paragraf atau judul)."""
    page: int
    text: str
    is_heading: bool = False


class Chunk(BaseModel):
    chunk_id: str
    pack: str
    source_file: str
    section: Optional[str] = None
    page_start: int
    page_end: int
    text: str
    n_words: int


class RetrievedChunk(BaseModel):
    rank: int
    score: float          # cosine similarity (embedding ternormalisasi, inner product)
    chunk: Chunk

ACTIONS = [
    "EXPLAIN_CONCEPT", "ASK_QUESTION", "GIVE_HINT", "REQUEST_REVISION",
    "SHOW_EXAMPLE", "ASK_REFLECTION", "INCREASE_DIFFICULTY", "DECREASE_DIFFICULTY",
]


class GoldQuery(BaseModel):
    query_id: str
    query: str
    lang: str                      # "en" | "id"
    concepts: list[str]
    expected_action: Optional[str] = None
    split: str                     # "dev" | "test"
    relevance: dict[str, int]      # chunk_id -> 1 (terkait) | 2 (menjawab langsung)
    judged: list[str]              # semua chunk yang dinilai (termasuk skor 0)