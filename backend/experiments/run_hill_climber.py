"""
Run Parallel Hill Climber evolution experiment
"""
import sys
import os
import json
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from genome.cppn import CPPNGenome
from algorithms.hill_climber import ParallelHillClimber
from algorithms.pipeline import Evaluator

# ===== SETTINGS =====
POPULATION_SIZE = 10    # Number of parallel lineages
GENERATIONS = 200       # Number of generations to run
CHECKPOINT_EVERY = 10   # Save checkpoint every N generations
OUTPUT_DIR = "results" # Output directory for results
# ====================

def main():
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUTPUT_DIR, f"hill_climber_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    # Setup logging to file
    log_file = os.path.join(run_dir, "log.txt")

    def log(msg):
        print(msg)
        with open(log_file, "a") as f:
            f.write(f"{datetime.now().strftime('%H:%M:%S')} | {msg}\n")

    log(f"Starting Parallel Hill Climber")
    log(f"  Population: {POPULATION_SIZE}")
    log(f"  Generations: {GENERATIONS}")
    log(f"  Output: {run_dir}")
    log("-" * 50)

    # Save settings
    settings = {
        "algorithm": "ParallelHillClimber",
        "population_size": POPULATION_SIZE,
        "generations": GENERATIONS,
        "timestamp": timestamp
    }
    with open(os.path.join(run_dir, "settings.json"), "w") as f:
        json.dump(settings, f, indent=2)

    # Create evaluator
    evaluator = Evaluator(config_path="configs/config.yaml")

    # Create hill climber
    hc = ParallelHillClimber(
        population_size=POPULATION_SIZE,
        genome_class=CPPNGenome,
        evaluator=evaluator
    )

    # Callback for progress and checkpointing
    def on_generation(gen, stats):
        log(f"Gen {stats['generation']:3d} | "
            f"Best: {stats['best_fitness']:.4f} | "
            f"Mean: {stats['mean_fitness']:.4f} | "
            f"Improvements: {stats['improvements']}")

        # Save checkpoint
        if stats['generation'] % CHECKPOINT_EVERY == 0:
            checkpoint_path = os.path.join(run_dir, f"checkpoint_gen{stats['generation']}.npy")
            np.save(checkpoint_path, hc.best_genome.to_dict())
            log(f"  -> Saved checkpoint")

    # Run evolution
    history = hc.run(GENERATIONS, callback=on_generation)

    log("-" * 50)
    log(f"Evolution complete!")
    log(f"Best fitness: {hc.best_fitness:.4f}")

    # Save final results
    if hc.best_genome:
        np.save(os.path.join(run_dir, "best_genome.npy"), hc.best_genome.to_dict())
        log("Saved best_genome.npy")

    np.save(os.path.join(run_dir, "fitness_history.npy"), history)
    log("Saved fitness_history.npy")

    log(f"\nAll results saved to: {run_dir}")

if __name__ == "__main__":
    main()
