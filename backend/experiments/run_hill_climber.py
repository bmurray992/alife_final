"""
Run Parallel Hill Climber evolution experiment
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from genome.cppn import CPPNGenome
from algorithms.hill_climber import ParallelHillClimber
from algorithms.pipeline import Evaluator

def main():
    # Settings
    population_size = 8  # Number of parallel lineages
    generations = 10     # Number of generations to run

    print(f"Starting Parallel Hill Climber")
    print(f"  Population: {population_size}")
    print(f"  Generations: {generations}")
    print("-" * 40)

    # Create evaluator (connects to simulator)
    evaluator = Evaluator(config_path="configs/config.yaml")

    # Create hill climber
    hc = ParallelHillClimber(
        population_size=population_size,
        genome_class=CPPNGenome,
        evaluator=evaluator
    )

    # Callback to print progress
    def on_generation(gen, stats):
        print(f"Gen {stats['generation']:3d} | "
              f"Best: {stats['best_fitness']:.4f} | "
              f"Mean: {stats['mean_fitness']:.4f} | "
              f"Improvements: {stats['improvements']}")

    # Run evolution
    history = hc.run(generations, callback=on_generation)

    print("-" * 40)
    print(f"Evolution complete!")
    print(f"Best fitness: {hc.best_fitness:.4f}")

    # Save best genome
    if hc.best_genome:
        best_data = hc.best_genome.to_dict()
        np.save("best_genome.npy", best_data)
        print("Saved best genome to best_genome.npy")

    # Save history
    np.save("fitness_history.npy", history)
    print("Saved fitness history to fitness_history.npy")

if __name__ == "__main__":
    main()
