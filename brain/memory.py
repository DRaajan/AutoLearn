"""
Memory System for the AutoLearn Brain.

Three-tier architecture:
1. Working Memory - transformer's attention context (inherent in model)
2. Episodic Memory - SQLite-backed task history with vector retrieval
3. Semantic Memory - learned concept embeddings updated via EMA
"""

import json
import logging
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import BrainConfig

logger = logging.getLogger(__name__)


@dataclass
class EpisodicRecord:
    """A single episodic memory entry."""
    task_id: str
    timestamp: float
    task_text: str
    task_type: str
    task_vector: np.ndarray  # d_model-dimensional
    action_plan: str
    execution_success: bool
    execution_output: str
    reward_signal: float  # +1.0 success, -0.5 failure
    duration: float

    @staticmethod
    def create(
        task_text: str,
        task_type: str,
        task_vector: np.ndarray,
        action_plan: str = "",
        execution_success: bool = False,
        execution_output: str = "",
        reward_signal: float = 0.0,
        duration: float = 0.0,
    ) -> "EpisodicRecord":
        return EpisodicRecord(
            task_id=str(uuid.uuid4()),
            timestamp=time.time(),
            task_text=task_text,
            task_type=task_type,
            task_vector=task_vector,
            action_plan=action_plan,
            execution_success=execution_success,
            execution_output=execution_output,
            reward_signal=reward_signal,
            duration=duration,
        )


class EpisodicMemory:
    """
    Persistent episodic memory backed by SQLite.

    Stores task execution records with d_model-dimensional vectors.
    Supports cosine similarity retrieval for finding similar past tasks.
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS episodes (
        task_id TEXT PRIMARY KEY,
        timestamp REAL NOT NULL,
        task_text TEXT NOT NULL,
        task_type TEXT NOT NULL,
        task_vector BLOB NOT NULL,
        action_plan TEXT,
        execution_success INTEGER,
        execution_output TEXT,
        reward_signal REAL,
        duration REAL
    );
    CREATE INDEX IF NOT EXISTS idx_episodes_type ON episodes(task_type);
    CREATE INDEX IF NOT EXISTS idx_episodes_timestamp ON episodes(timestamp);
    """

    def __init__(self, config: BrainConfig):
        self.config = config
        self.db_path = config.memory_dir / "episodic.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

        # In-memory cache for fast vector retrieval
        self._vectors: List[np.ndarray] = []
        self._records: List[EpisodicRecord] = []
        self._load_cache()

    def _init_schema(self):
        self.conn.executescript(self.SCHEMA)
        self.conn.commit()

    def _load_cache(self):
        """Load all vectors into memory for fast retrieval."""
        cursor = self.conn.execute(
            "SELECT task_id, timestamp, task_text, task_type, task_vector, "
            "action_plan, execution_success, execution_output, "
            "reward_signal, duration FROM episodes ORDER BY timestamp"
        )
        self._vectors = []
        self._records = []
        for row in cursor:
            vec = np.frombuffer(row[4], dtype=np.float32).copy()
            record = EpisodicRecord(
                task_id=row[0],
                timestamp=row[1],
                task_text=row[2],
                task_type=row[3],
                task_vector=vec,
                action_plan=row[5] or "",
                execution_success=bool(row[6]),
                execution_output=row[7] or "",
                reward_signal=row[8] or 0.0,
                duration=row[9] or 0.0,
            )
            self._vectors.append(vec)
            self._records.append(record)
        logger.info(f"Episodic memory loaded: {len(self._records)} records")

    def store(self, record: EpisodicRecord):
        """Store a new episodic record."""
        vec_bytes = record.task_vector.astype(np.float32).tobytes()
        self.conn.execute(
            "INSERT OR REPLACE INTO episodes "
            "(task_id, timestamp, task_text, task_type, task_vector, "
            "action_plan, execution_success, execution_output, "
            "reward_signal, duration) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record.task_id,
                record.timestamp,
                record.task_text,
                record.task_type,
                vec_bytes,
                record.action_plan,
                int(record.execution_success),
                record.execution_output,
                record.reward_signal,
                record.duration,
            ),
        )
        self.conn.commit()

        # Update cache
        self._vectors.append(record.task_vector.astype(np.float32))
        self._records.append(record)

        # Enforce capacity limit
        if len(self._records) > self.config.episodic_memory_capacity:
            self._prune_oldest()

    def retrieve(
        self, query_vector: np.ndarray, k: int = None
    ) -> List[EpisodicRecord]:
        """
        Find k most similar past tasks by cosine similarity.

        Args:
            query_vector: (d_model,) numpy array
            k: number of results (default: config.episodic_retrieval_k)

        Returns:
            List of EpisodicRecord, sorted by similarity (most similar first)
        """
        if k is None:
            k = self.config.episodic_retrieval_k

        if len(self._vectors) == 0:
            return []

        query = query_vector.astype(np.float32).flatten()
        query_norm = np.linalg.norm(query) + 1e-8

        # Stack all vectors and compute cosine similarities
        all_vecs = np.stack(self._vectors)
        norms = np.linalg.norm(all_vecs, axis=1) + 1e-8
        sims = np.dot(all_vecs, query) / (norms * query_norm)

        # Get top-k indices
        k = min(k, len(self._records))
        top_indices = np.argsort(sims)[-k:][::-1]

        return [self._records[i] for i in top_indices]

    def retrieve_by_type(
        self, task_type: str, limit: int = 10
    ) -> List[EpisodicRecord]:
        """Retrieve recent records of a specific task type."""
        return [
            r for r in reversed(self._records)
            if r.task_type == task_type
        ][:limit]

    def get_success_rate(self, task_type: str = None) -> float:
        """Get overall or per-type success rate."""
        records = self._records
        if task_type:
            records = [r for r in records if r.task_type == task_type]
        if not records:
            return 0.0
        return sum(1 for r in records if r.execution_success) / len(records)

    def size(self) -> int:
        return len(self._records)

    def _prune_oldest(self):
        """Remove oldest records to stay within capacity."""
        excess = len(self._records) - self.config.episodic_memory_capacity
        if excess <= 0:
            return

        # Remove from DB
        oldest_ids = [r.task_id for r in self._records[:excess]]
        placeholders = ",".join("?" * len(oldest_ids))
        self.conn.execute(
            f"DELETE FROM episodes WHERE task_id IN ({placeholders})",
            oldest_ids,
        )
        self.conn.commit()

        # Remove from cache
        self._records = self._records[excess:]
        self._vectors = self._vectors[excess:]

    def close(self):
        self.conn.close()


class SemanticMemory:
    """
    Learned concept embeddings that evolve over time.

    Stores named concepts as d_model-dimensional vectors.
    Updated via exponential moving average after each relevant task.
    """

    def __init__(self, config: BrainConfig):
        self.config = config
        self.store_path = config.memory_dir / "semantic.json"
        self.d_model = config.d_model

        # concept_name -> numpy array (d_model,)
        self.concepts: Dict[str, np.ndarray] = {}
        self._load()

    def _load(self):
        """Load concepts from disk."""
        if self.store_path.exists():
            with open(self.store_path, "r") as f:
                data = json.load(f)
            for name, vec_list in data.items():
                self.concepts[name] = np.array(vec_list, dtype=np.float32)
            logger.info(f"Semantic memory loaded: {len(self.concepts)} concepts")

    def save(self):
        """Persist concepts to disk."""
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        data = {name: vec.tolist() for name, vec in self.concepts.items()}
        with open(self.store_path, "w") as f:
            json.dump(data, f)

    def update_concept(
        self, name: str, new_vector: np.ndarray, lr: float = None
    ):
        """
        Update a concept embedding via exponential moving average.

        If the concept doesn't exist, it is created.
        """
        if lr is None:
            lr = self.config.semantic_memory_ema_lr

        vec = new_vector.astype(np.float32).flatten()

        if name in self.concepts:
            self.concepts[name] = (
                (1 - lr) * self.concepts[name] + lr * vec
            )
        else:
            self.concepts[name] = vec.copy()

    def retrieve_relevant(
        self, query_vector: np.ndarray, k: int = None
    ) -> List[Tuple[str, np.ndarray]]:
        """
        Find k most relevant concepts by cosine similarity.

        Returns:
            List of (concept_name, concept_vector) tuples
        """
        if k is None:
            k = self.config.semantic_retrieval_k

        if not self.concepts:
            return []

        query = query_vector.astype(np.float32).flatten()
        query_norm = np.linalg.norm(query) + 1e-8

        scored = []
        for name, vec in self.concepts.items():
            sim = np.dot(vec, query) / (np.linalg.norm(vec) * query_norm + 1e-8)
            scored.append((name, vec, sim))

        scored.sort(key=lambda x: x[2], reverse=True)
        return [(name, vec) for name, vec, _ in scored[:k]]

    def get_concept(self, name: str) -> Optional[np.ndarray]:
        """Get a specific concept vector."""
        return self.concepts.get(name)

    def list_concepts(self) -> List[str]:
        """List all known concept names."""
        return list(self.concepts.keys())

    def size(self) -> int:
        return len(self.concepts)


class MemoryManager:
    """
    Manages all memory tiers and provides a unified interface.
    """

    def __init__(self, config: BrainConfig):
        self.config = config
        self.episodic = EpisodicMemory(config)
        self.semantic = SemanticMemory(config)

    def store_episode(self, record: EpisodicRecord):
        """Store an episodic record and update semantic memory."""
        self.episodic.store(record)

        # Update semantic concept for this task type
        self.semantic.update_concept(
            record.task_type, record.task_vector
        )

        # Extract and update concept keywords from task text
        keywords = self._extract_concept_keywords(record.task_text)
        for keyword in keywords:
            self.semantic.update_concept(keyword, record.task_vector)

    def retrieve_context(
        self, query_vector: np.ndarray, task_type: str = None
    ) -> Dict[str, Any]:
        """
        Retrieve full memory context for a task.

        Returns dict with:
        - 'episodic': list of similar past EpisodicRecords
        - 'semantic': list of (concept_name, vector) tuples
        - 'success_rate': historical success rate for this task type
        """
        episodes = self.episodic.retrieve(query_vector)
        concepts = self.semantic.retrieve_relevant(query_vector)
        success_rate = (
            self.episodic.get_success_rate(task_type)
            if task_type
            else self.episodic.get_success_rate()
        )

        return {
            "episodic": episodes,
            "semantic": concepts,
            "success_rate": success_rate,
        }

    def format_memory_text(self, context: Dict[str, Any]) -> str:
        """
        Format memory context as text for injection into encoder input.

        Returns text like:
        [MEMORY] Past: "Create a Flask app"... succeeded (0.5s).
        Concept: web_development. Concept: python. [/MEMORY]
        """
        parts = ["[MEMORY]"]

        for ep in context.get("episodic", [])[:3]:
            status = "succeeded" if ep.execution_success else "failed"
            text_preview = ep.task_text[:60].replace("\n", " ")
            parts.append(f'Past: "{text_preview}" {status} ({ep.duration:.1f}s).')

        for name, _ in context.get("semantic", [])[:3]:
            parts.append(f"Concept: {name}.")

        sr = context.get("success_rate", 0.0)
        parts.append(f"Success rate: {sr:.0%}.")
        parts.append("[/MEMORY]")

        return " ".join(parts)

    def save(self):
        """Persist all memory to disk."""
        self.semantic.save()
        # Episodic memory auto-persists via SQLite

    def close(self):
        """Clean shutdown."""
        self.save()
        self.episodic.close()

    @staticmethod
    def _extract_concept_keywords(text: str) -> List[str]:
        """Extract concept-level keywords from task text."""
        keywords = []
        text_lower = text.lower()

        concept_patterns = {
            "web_development": ["web", "website", "http", "api", "rest", "html"],
            "data_analysis": ["data", "analysis", "csv", "statistics", "pandas"],
            "machine_learning": ["ml", "machine learning", "neural", "model", "train"],
            "file_management": ["file", "folder", "directory", "organize", "copy"],
            "system_admin": ["system", "process", "service", "monitor", "disk"],
            "web_scraping": ["scrape", "crawl", "extract", "beautifulsoup"],
            "automation": ["automate", "schedule", "batch", "pipeline"],
            "database": ["database", "sql", "sqlite", "postgres", "query"],
            "testing": ["test", "pytest", "unittest", "coverage"],
            "deployment": ["deploy", "docker", "container", "kubernetes"],
            "python": ["python", "pip", "venv", "django", "flask"],
            "javascript": ["javascript", "node", "npm", "react", "express"],
            "networking": ["network", "socket", "ping", "port", "http"],
        }

        for concept, triggers in concept_patterns.items():
            if any(t in text_lower for t in triggers):
                keywords.append(concept)

        return keywords
