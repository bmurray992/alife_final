# backend/database.py
"""
SQLite database module for persistent genome storage.
Enables storing evolution results and using them as seed populations.
"""

import sqlite3
import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from contextlib import contextmanager

# Database location in project root
DB_PATH = Path(__file__).parent.parent / "evosim.db"

# Schema definition
SCHEMA = """
-- Runs table: stores metadata about evolution runs
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT UNIQUE NOT NULL,
    algorithm TEXT NOT NULL,
    population_size INTEGER,
    generations INTEGER,
    best_fitness REAL,
    initial_best_fitness REAL,
    final_best_fitness REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    status TEXT DEFAULT 'completed'
);

-- Genomes table: stores individual genomes with fitness
CREATE TABLE IF NOT EXISTS genomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    generation INTEGER,
    fitness REAL,
    genome_data TEXT NOT NULL,
    is_best BOOLEAN DEFAULT FALSE,
    phase TEXT DEFAULT 'final',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

-- Indexes for fast queries
CREATE INDEX IF NOT EXISTS idx_genomes_fitness ON genomes(fitness DESC);
CREATE INDEX IF NOT EXISTS idx_genomes_run ON genomes(run_id);
CREATE INDEX IF NOT EXISTS idx_genomes_is_best ON genomes(is_best);
CREATE INDEX IF NOT EXISTS idx_genomes_phase ON genomes(phase);
"""

# Migration queries for existing databases
MIGRATIONS = [
    "ALTER TABLE genomes ADD COLUMN phase TEXT DEFAULT 'final'",
    "ALTER TABLE runs ADD COLUMN initial_best_fitness REAL",
    "ALTER TABLE runs ADD COLUMN final_best_fitness REAL",
]


@contextmanager
def get_db():
    """Context manager for database connections."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Initialize database with schema and run migrations."""
    with get_db() as conn:
        conn.executescript(SCHEMA)
        # Run migrations for existing databases
        for migration in MIGRATIONS:
            try:
                conn.execute(migration)
            except sqlite3.OperationalError:
                # Column already exists, skip
                pass
    print(f"Database initialized at {DB_PATH}")


def save_run(
    run_id: str,
    algorithm: str,
    population_size: int,
    generations: int,
    best_fitness: float,
    status: str = "completed"
) -> int:
    """Save a run to the database. Returns the run's database ID."""
    with get_db() as conn:
        cursor = conn.execute(
            """
            INSERT OR REPLACE INTO runs
            (run_id, algorithm, population_size, generations, best_fitness, status)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, algorithm, population_size, generations, best_fitness, status)
        )
        return cursor.lastrowid


def update_run_status(run_id: str, status: str, best_fitness: float = None):
    """Update run status and optionally best fitness."""
    with get_db() as conn:
        if best_fitness is not None:
            conn.execute(
                "UPDATE runs SET status = ?, best_fitness = ?, final_best_fitness = ? WHERE run_id = ?",
                (status, best_fitness, best_fitness, run_id)
            )
        else:
            conn.execute(
                "UPDATE runs SET status = ? WHERE run_id = ?",
                (status, run_id)
            )


def update_run_initial_fitness(run_id: str, initial_fitness: float):
    """Update the initial best fitness for a run."""
    with get_db() as conn:
        conn.execute(
            "UPDATE runs SET initial_best_fitness = ? WHERE run_id = ?",
            (initial_fitness, run_id)
        )


def save_genome(
    run_id: str,
    generation: int,
    fitness: float,
    genome_dict: Dict[str, Any],
    is_best: bool = False,
    phase: str = 'final'
) -> int:
    """Save a single genome to the database. Returns genome's database ID."""
    genome_json = json.dumps(genome_dict)
    with get_db() as conn:
        cursor = conn.execute(
            """
            INSERT INTO genomes (run_id, generation, fitness, genome_data, is_best, phase)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, generation, fitness, genome_json, is_best, phase)
        )
        return cursor.lastrowid


def save_best_genome(
    run_id: str,
    generation: int,
    fitness: float,
    genome_dict: Dict[str, Any],
    phase: str = 'final'
) -> int:
    """Save a best genome with phase marker ('initial' or 'final')."""
    return save_genome(
        run_id=run_id,
        generation=generation,
        fitness=fitness,
        genome_dict=genome_dict,
        is_best=True,
        phase=phase
    )


def get_best_genome_by_phase(run_id: str, phase: str) -> Optional[Dict[str, Any]]:
    """Get the best genome for a run by phase ('initial' or 'final')."""
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT * FROM genomes
            WHERE run_id = ? AND phase = ? AND is_best = TRUE
            ORDER BY fitness DESC
            LIMIT 1
            """,
            (run_id, phase)
        ).fetchone()

        if row:
            result = dict(row)
            result['genome_data'] = json.loads(result['genome_data'])
            return result
        return None


def save_population(
    run_id: str,
    generation: int,
    population: List[Any],  # List of genome objects with to_dict() method
    fitnesses: List[float]
):
    """Save entire population to database."""
    if len(population) != len(fitnesses):
        raise ValueError("Population and fitnesses must have same length")

    # Find best genome
    best_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])

    with get_db() as conn:
        for i, (genome, fitness) in enumerate(zip(population, fitnesses)):
            genome_json = json.dumps(genome.to_dict())
            is_best = (i == best_idx)
            conn.execute(
                """
                INSERT INTO genomes (run_id, generation, fitness, genome_data, is_best)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, generation, fitness, genome_json, is_best)
            )


def get_run(run_id: str) -> Optional[Dict[str, Any]]:
    """Get a single run by ID."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM runs WHERE run_id = ?",
            (run_id,)
        ).fetchone()
        if row:
            return dict(row)
        return None


def get_all_runs() -> List[Dict[str, Any]]:
    """Get all runs with metadata."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM runs ORDER BY created_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def get_genomes_from_run(
    run_id: str,
    limit: Optional[int] = None,
    best_only: bool = False
) -> List[Dict[str, Any]]:
    """Get genomes from a specific run."""
    with get_db() as conn:
        query = "SELECT * FROM genomes WHERE run_id = ?"
        params = [run_id]

        if best_only:
            query += " AND is_best = TRUE"

        query += " ORDER BY fitness DESC"

        if limit:
            query += " LIMIT ?"
            params.append(limit)

        rows = conn.execute(query, params).fetchall()

        results = []
        for row in rows:
            genome_entry = dict(row)
            genome_entry['genome_data'] = json.loads(genome_entry['genome_data'])
            results.append(genome_entry)

        return results


def get_top_genomes(
    n: int,
    algorithm: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Get top N genomes across all runs, optionally filtered by algorithm."""
    with get_db() as conn:
        if algorithm:
            query = """
                SELECT g.*, r.algorithm
                FROM genomes g
                JOIN runs r ON g.run_id = r.run_id
                WHERE r.algorithm = ?
                ORDER BY g.fitness DESC
                LIMIT ?
            """
            params = [algorithm, n]
        else:
            query = """
                SELECT g.*, r.algorithm
                FROM genomes g
                JOIN runs r ON g.run_id = r.run_id
                ORDER BY g.fitness DESC
                LIMIT ?
            """
            params = [n]

        rows = conn.execute(query, params).fetchall()

        results = []
        for row in rows:
            genome_entry = dict(row)
            genome_entry['genome_data'] = json.loads(genome_entry['genome_data'])
            results.append(genome_entry)

        return results


def get_genome_by_id(genome_id: int) -> Optional[Dict[str, Any]]:
    """Get a specific genome by its database ID."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM genomes WHERE id = ?",
            (genome_id,)
        ).fetchone()

        if row:
            result = dict(row)
            result['genome_data'] = json.loads(result['genome_data'])
            return result
        return None


def delete_run(run_id: str):
    """Delete a run and all its genomes."""
    with get_db() as conn:
        conn.execute("DELETE FROM genomes WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))


def get_genome_count(run_id: Optional[str] = None) -> int:
    """Get total genome count, optionally for a specific run."""
    with get_db() as conn:
        if run_id:
            row = conn.execute(
                "SELECT COUNT(*) as count FROM genomes WHERE run_id = ?",
                (run_id,)
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) as count FROM genomes").fetchone()
        return row['count']
