# backend/api.py
"""
FastAPI backend for EvoSim - Evolution management API
Endpoints:
  POST /evolution/start - Start a new evolution run (with optional seed population)
  GET /evolution/status - Get current progress
  POST /evolution/stop - Stop running evolution
  GET /runs - List completed runs
  GET /runs/{run_id}/best - Get best genome from a run
  GET /runs/{run_id}/robot - Get robot topology for visualization
  GET /runs/{run_id}/comparison - Get initial vs final genome comparison
  GET /genomes - List saved genomes with filters
  GET /genomes/{id} - Get specific genome
  POST /visualize/{run_id} - Launch physics visualizer
"""

import sys
import os
import json
import threading
import subprocess
import socket
import tempfile
from datetime import datetime
from typing import Optional, List
from pathlib import Path

BACKEND_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = BACKEND_DIR.parent

sys.path.insert(0, str(BACKEND_DIR))

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np

from genome.cppn import CPPNGenome
from algorithms.hill_climber import ParallelHillClimber
from algorithms.genetic import GeneticAlgorithm
from algorithms.afpo import AFPO
from algorithms.pipeline import Evaluator
from robot import genome_to_robot
import database as db

app = FastAPI(title="EvoSim API", version="1.0.0")

# Initialize database on startup
@app.on_event("startup")
def startup_event():
    db.init_db()

#CORS middleware
app.add_middleware(
  CORSMiddleware,
  allow_origins=[
    "*",
    "https://bryan-w-murray.com",
    "https://www.bryan-w-murray.com",
    "http://localhost:3000",
    "http://localhost:8000",
  ],
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)

# Global state to track running evolution
evolution_state = {
  "running": False,
  "algorithm": None,
  "generation": 0,
  "max_generations": 0,
  "best_fitness": 0.0,
  "history": [],
  "run_id": None,
  "stop_requested": False,
}
state_lock = threading.Lock()

RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

# ===== Pydantic Models for request/response validation
class EvolutionConfig(BaseModel):
  algorithm: str = "hill_climber"
  population_size: int = 10
  generations: int = 50
  seed_run_id: Optional[str] = None  # Run ID to use as seed population

class EvolutionStatus(BaseModel):
  running: bool
  algorithm: Optional[str]
  generation: int
  max_generations: int 
  best_fitness: float

# --- Background Task ---
def run_evolution(config: EvolutionConfig):
  """
  Background task that runs evolution
  """
  global evolution_state
  # Create run directory with timestamp
  timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  current_run = f"{config.algorithm}_{timestamp}"
  run_dir = RESULTS_DIR / current_run

  # Create evaluator (connects genomes to simulator)
  evaluator = Evaluator(config_path=str(CONFIG_PATH))

  # Load seed genomes if specified
  seed_genomes = None
  if config.seed_run_id:
    seed_data = db.get_genomes_from_run(config.seed_run_id)
    if seed_data:
      seed_genomes = [CPPNGenome.from_dict(g['genome_data']) for g in seed_data]
      print(f"Loaded {len(seed_genomes)} seed genomes from {config.seed_run_id}")

  # Initialize correct algorithm based on config.algorithm
  if config.algorithm == "hill_climber":
    alg = ParallelHillClimber(config.population_size, CPPNGenome, evaluator)
  elif config.algorithm == "genetic":
    alg = GeneticAlgorithm(config.population_size, CPPNGenome, evaluator)
  elif config.algorithm == "afpo":
    alg = AFPO(config.population_size, CPPNGenome, evaluator)
  else:
    with state_lock:
      evolution_state["running"] = False
    return  # Unknown algorithm, just exit

  # Initialize with seed genomes or random
  alg.initialize(seed_genomes=seed_genomes)

  # Create run directory early for initial genome save
  run_dir = RESULTS_DIR / current_run
  run_dir.mkdir(parents=True, exist_ok=True)

  # Save initial best genome (pre-training)
  initial_best_fitness = alg.best_fitness
  if alg.best_genome:
    np.save(run_dir / "initial_best_genome.npy", alg.best_genome.to_dict())

  # Save run to database as "running"
  db.save_run(
    run_id=current_run,
    algorithm=config.algorithm,
    population_size=config.population_size,
    generations=config.generations,
    best_fitness=0.0,
    status="running"
  )

  # Save initial best genome to database
  if alg.best_genome:
    db.save_best_genome(
      run_id=current_run,
      generation=0,
      fitness=initial_best_fitness,
      genome_dict=alg.best_genome.to_dict(),
      phase='initial'
    )
    db.update_run_initial_fitness(current_run, initial_best_fitness)

  # Run Evolution loop, updating evolution_state each gen
  evolution_state["running"] = True
  evolution_state["algorithm"] = config.algorithm
  evolution_state["generation"] = 0
  evolution_state["max_generations"] = config.generations
  evolution_state["best_fitness"] = 0.0
  evolution_state["history"] = []
  evolution_state["run_id"] = current_run
  evolution_state["stop_requested"] = False

  final_gen = 0
  for gen in range(config.generations):
    generation_details = alg.step()
    final_gen = gen + 1
    with state_lock:
      evolution_state["generation"] = gen + 1
      evolution_state["best_fitness"] = alg.best_fitness
      evolution_state["history"].append(generation_details)
      if evolution_state["stop_requested"]:
        break

  # Save checkpoints and final results
  with open(run_dir / "history.json", "w") as f:
    json.dump(evolution_state["history"], f, indent=2)

  # Save final best genome to file and database
  if alg.best_genome:
    np.save(run_dir / "best_genome.npy", alg.best_genome.to_dict())
    db.save_best_genome(
      run_id=current_run,
      generation=final_gen,
      fitness=alg.best_fitness,
      genome_dict=alg.best_genome.to_dict(),
      phase='final'
    )

  # Save population to database
  population = alg.get_population()
  fitnesses = alg.get_fitnesses()
  if population and fitnesses:
    db.save_population(current_run, final_gen, population, fitnesses)

  # Update run status in database
  db.update_run_status(current_run, "completed", alg.best_fitness)

  with state_lock:
    evolution_state["running"] = False
    evolution_state["algorithm"] = None
    evolution_state["generation"] = 0
    evolution_state["max_generations"] = 0
    evolution_state["best_fitness"] = 0.0
    evolution_state["history"] = []
    evolution_state["run_id"] = None
    evolution_state["stop_requested"] = False

# ----- API Endpoints ----
@app.get('/')
def root():
  return {"message": "EvoSim", "version": "1.0.0"}

@app.get('/health')
def health_check():
  """Health check endpoint for frontend status indicator."""
  return {"status": "ok"}

@app.post("/evolution/start")
def start_evolution(config: EvolutionConfig, background_tasks: BackgroundTasks):
  """
  Start a new evolution run
  """
  # Check if evolution is already running - return 400 error if so
  if evolution_state["running"]:
    raise HTTPException(status_code=400, detail="Evolution already running") 
  
  # Add run_evolution to background_tasks
  background_tasks.add_task(run_evolution, config)

  # Return success message
  return {"message": f"Evolution started with algorithm {config.algorithm}", "run_id": evolution_state["run_id"]}

@app.get("/evolution/status", response_model=EvolutionStatus)
def get_status():
  """
  Get current evolution status
  """
  with state_lock:
    return EvolutionStatus(
      running=evolution_state["running"],
      algorithm=evolution_state["algorithm"],
      generation=evolution_state["generation"],
      max_generations=evolution_state["max_generations"],
      best_fitness=evolution_state["best_fitness"]
    )
  
@app.post("/evolution/stop")
def stop_evolution():
  """
  Stop the currently running evolution
  """
  with state_lock:
    if not evolution_state["running"]:
      raise HTTPException(status_code=400, detail="No evolution is currently running")
    evolution_state["stop_requested"] = True
    return {"message": "Stop requested for current evolution run"}
  
@app.get("/runs")
def list_runs():
  """
  List completed runs with metadata
  """
  runs = []
  if RESULTS_DIR.exists():
    for run_dir in RESULTS_DIR.iterdir():
      if run_dir.is_dir():
        run_info = {
          "run_id": run_dir.name,
          "algorithm": run_dir.name.split("_")[0],
          "generations": None,
          "best_fitness": None
        }
        # Try to load history.json for run details
        history_path = run_dir / "history.json"
        fitness_history_path = run_dir / "fitness_history.npy"
        if history_path.exists():
          try:
            with open(history_path, "r") as f:
              history = json.load(f)
              run_info["generations"] = len(history)
              if history:
                # Get best fitness from history
                best = max((h.get("best_fitness", 0) for h in history if isinstance(h, dict)), default=0)
                run_info["best_fitness"] = best
          except Exception as e:
            print(f"Error loading history for {run_dir.name}: {e}")
        elif fitness_history_path.exists():
          # Handle old format from run.py (array of dicts with best_fitness)
          try:
            fitness_history = np.load(fitness_history_path, allow_pickle=True)
            run_info["generations"] = len(fitness_history)
            # Extract best_fitness from each generation dict
            if len(fitness_history) > 0:
              if isinstance(fitness_history[0], dict):
                best = max(h.get("best_fitness", 0) for h in fitness_history)
              else:
                best = float(np.max(fitness_history))
              run_info["best_fitness"] = best
          except Exception as e:
            print(f"Error loading fitness_history for {run_dir.name}: {e}")
        runs.append(run_info)
  return {"runs": runs}

@app.delete("/runs/{run_id}")
def delete_run(run_id: str):
  """
  Delete a run and all its associated data.
  """
  run_dir = RESULTS_DIR / run_id

  # Delete from database
  db.delete_run(run_id)

  # Delete results directory if it exists
  if run_dir.exists():
    import shutil
    try:
      shutil.rmtree(run_dir)
    except Exception as e:
      print(f"Warning: Could not delete run directory: {e}")

  return {"message": f"Run {run_id} deleted successfully"}


@app.get("/runs/{run_id}/best")
def get_best_genome(run_id: str):
  """
  Get best genome from a run, including computed mask for visualization
  """
  run_dir = RESULTS_DIR / run_id
  if not run_dir.exists():
    raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

  best_genome_path = run_dir / "best_genome.npy"
  if not best_genome_path.exists():
    raise HTTPException(status_code=404, detail=f"Best genome not found for run {run_id}")

  best_genome_dict = np.load(best_genome_path, allow_pickle=True).item()

  # Reconstruct genome and compute mask for visualization
  try:
    genome = CPPNGenome.from_dict(best_genome_dict)
    mask = genome.to_mask(dim=8)
    if mask is not None:
      best_genome_dict["mask"] = mask.tolist()
    else:
      best_genome_dict["mask"] = [[0]*8 for _ in range(8)]
  except Exception as e:
    print(f"Error computing mask: {e}")
    best_genome_dict["mask"] = [[0]*8 for _ in range(8)]

  # Load history to get best fitness
  history_path = run_dir / "history.json"
  best_fitness = None
  total_generations = None
  if history_path.exists():
    try:
      with open(history_path, "r") as f:
        history = json.load(f)
        total_generations = len(history)
        if history:
          best_fitness = max(h.get("best_fitness", 0) for h in history if isinstance(h, dict))
    except:
      pass

  return {
    "best_genome": best_genome_dict,
    "best_fitness": best_fitness,
    "generations": total_generations
  }

@app.get("/runs/{run_id}/robot")
def get_robot_topology(run_id: str):
  """
  Get robot topology (masses and springs) for visualization
  """
  run_dir = RESULTS_DIR / run_id
  if not run_dir.exists():
    raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

  best_genome_path = run_dir / "best_genome.npy"
  if not best_genome_path.exists():
    raise HTTPException(status_code=404, detail=f"Best genome not found for run {run_id}")

  try:
    # Load and reconstruct genome
    best_genome_dict = np.load(best_genome_path, allow_pickle=True).item()
    genome = CPPNGenome.from_dict(best_genome_dict)

    # Convert genome to robot
    robot = genome_to_robot(genome)
    if robot is None:
      raise HTTPException(status_code=400, detail="Could not generate robot from genome")

    # Return robot topology for visualization
    return {
      "n_masses": int(robot["n_masses"]),
      "n_springs": int(robot["n_springs"]),
      "masses": robot["masses"].tolist(),  # [[x, y], ...]
      "springs": robot["springs"].tolist(),  # [[m1_idx, m2_idx], ...]
    }
  except HTTPException:
    raise
  except Exception as e:
    print(f"Error generating robot: {e}")
    raise HTTPException(status_code=500, detail=f"Error generating robot: {str(e)}")


@app.get("/runs/{run_id}/comparison")
def get_genome_comparison(run_id: str):
  """
  Get initial and final best genomes for comparison to show learning over time.
  """
  initial = db.get_best_genome_by_phase(run_id, 'initial')
  final = db.get_best_genome_by_phase(run_id, 'final')

  if not initial and not final:
    raise HTTPException(status_code=404, detail=f"No genomes found for run {run_id}")

  # Compute masks for visualization
  initial_mask = None
  final_mask = None

  if initial and initial.get('genome_data'):
    try:
      genome = CPPNGenome.from_dict(initial['genome_data'])
      mask = genome.to_mask(dim=8)
      initial_mask = mask.tolist() if mask is not None else None
    except Exception:
      pass

  if final and final.get('genome_data'):
    try:
      genome = CPPNGenome.from_dict(final['genome_data'])
      mask = genome.to_mask(dim=8)
      final_mask = mask.tolist() if mask is not None else None
    except Exception:
      pass

  initial_fitness = initial['fitness'] if initial else None
  final_fitness = final['fitness'] if final else None
  improvement = None
  if initial_fitness is not None and final_fitness is not None:
    improvement = final_fitness - initial_fitness

  return {
    "run_id": run_id,
    "initial": {
      "fitness": initial_fitness,
      "generation": initial['generation'] if initial else None,
      "mask": initial_mask,
      "genome_data": initial['genome_data'] if initial else None
    } if initial else None,
    "final": {
      "fitness": final_fitness,
      "generation": final['generation'] if final else None,
      "mask": final_mask,
      "genome_data": final['genome_data'] if final else None
    } if final else None,
    "improvement": improvement,
    "improvement_percent": (improvement / initial_fitness * 100) if improvement and initial_fitness else None
  }


# ===== Genome Database Endpoints =====

@app.get("/genomes")
def list_genomes(
  run_id: Optional[str] = None,
  algorithm: Optional[str] = None,
  limit: int = 50,
  best_only: bool = False
):
  """
  List saved genomes with optional filters.
  """
  if run_id:
    genomes = db.get_genomes_from_run(run_id, limit=limit, best_only=best_only)
  elif algorithm:
    genomes = db.get_top_genomes(limit, algorithm=algorithm)
  else:
    genomes = db.get_top_genomes(limit)

  # Convert to response format (without full genome data for listing)
  return {
    "genomes": [
      {
        "id": g["id"],
        "run_id": g["run_id"],
        "generation": g["generation"],
        "fitness": g["fitness"],
        "is_best": g["is_best"],
        "algorithm": g.get("algorithm"),
      }
      for g in genomes
    ]
  }


@app.get("/genomes/{genome_id}")
def get_genome(genome_id: int):
  """
  Get a specific genome by database ID.
  """
  genome = db.get_genome_by_id(genome_id)
  if not genome:
    raise HTTPException(status_code=404, detail=f"Genome {genome_id} not found")

  # Compute mask for visualization
  try:
    genome_obj = CPPNGenome.from_dict(genome["genome_data"])
    mask = genome_obj.to_mask(dim=8)
    if mask is not None:
      genome["mask"] = mask.tolist()
    else:
      genome["mask"] = [[0]*8 for _ in range(8)]
  except Exception as e:
    print(f"Error computing mask: {e}")
    genome["mask"] = [[0]*8 for _ in range(8)]

  return genome


# ===== Visualizer Endpoint =====

# Track running visualizer processes
visualizer_processes = {}

def find_free_port():
  """Find a free port for the visualizer."""
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(('', 0))
    return s.getsockname()[1]


@app.post("/visualize/{run_id}")
def launch_visualizer(run_id: str):
  """
  Launch physics visualizer for a run's best genome.
  Returns URL to access the visualization.
  """
  run_dir = RESULTS_DIR / run_id
  if not run_dir.exists():
    raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

  best_genome_path = run_dir / "best_genome.npy"
  if not best_genome_path.exists():
    raise HTTPException(status_code=404, detail=f"Best genome not found for run {run_id}")

  try:
    # Load genome and convert to robot
    genome_dict = np.load(best_genome_path, allow_pickle=True).item()
    genome = CPPNGenome.from_dict(genome_dict)
    robot = genome_to_robot(genome)

    if robot is None:
      raise HTTPException(status_code=400, detail="Could not generate robot from genome")

    # Save robot to temp file
    temp_dir = Path(tempfile.gettempdir())
    robot_file = temp_dir / f"evosim_viz_{run_id}.npy"
    np.save(str(robot_file), robot)

    # Find free port
    port = find_free_port()

    # Launch visualizer subprocess
    visualizer_path = PROJECT_ROOT / "frontend" / "visualizer.py"
    config_path = PROJECT_ROOT / "configs" / "config.yaml"

    # Kill existing visualizer for this run if any
    if run_id in visualizer_processes:
      try:
        visualizer_processes[run_id].terminate()
      except:
        pass

    # Set PYTHONPATH to include backend for imports
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BACKEND_DIR) + os.pathsep + env.get("PYTHONPATH", "")

    # Create log file for debugging
    log_file = temp_dir / f"evosim_viz_{run_id}.log"

    process = subprocess.Popen(
      [
        sys.executable,
        str(visualizer_path),
        "--input", str(robot_file),
        "--config", str(config_path),
        "--port", str(port)
      ],
      cwd=str(PROJECT_ROOT / "frontend"),  # Run from frontend dir for templates
      env=env,
      stdout=open(log_file, "w"),
      stderr=subprocess.STDOUT
    )

    visualizer_processes[run_id] = process

    # Wait briefly and check if process started
    import time
    time.sleep(1.5)

    if process.poll() is not None:
      # Process already exited - read log for error
      try:
        with open(log_file, "r") as f:
          error_log = f.read()
        print(f"Visualizer failed to start: {error_log[:500]}")
        raise HTTPException(status_code=500, detail=f"Visualizer failed to start. Check logs.")
      except:
        raise HTTPException(status_code=500, detail="Visualizer process exited immediately")

    return {
      "url": f"http://localhost:{port}",
      "port": port,
      "message": f"Visualizer launched for {run_id}"
    }

  except HTTPException:
    raise
  except Exception as e:
    print(f"Error launching visualizer: {e}")
    raise HTTPException(status_code=500, detail=f"Error launching visualizer: {str(e)}")


@app.delete("/visualize/{run_id}")
def stop_visualizer(run_id: str):
  """Stop a running visualizer."""
  if run_id in visualizer_processes:
    try:
      visualizer_processes[run_id].terminate()
      del visualizer_processes[run_id]
      return {"message": f"Visualizer stopped for {run_id}"}
    except Exception as e:
      raise HTTPException(status_code=500, detail=f"Error stopping visualizer: {str(e)}")
  else:
    raise HTTPException(status_code=404, detail=f"No visualizer running for {run_id}")


if __name__ == "__main__":
  import uvicorn
  uvicorn.run(app, host="0.0.0.0", port=5600)

