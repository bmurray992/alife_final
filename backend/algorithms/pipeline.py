# backend/algorithms/pipeline.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from robot import genome_to_robot
from simulator import Simulator
from utils import load_config

class Evaluator: 
  """Evaluates genomes by converting to robots and simulating """

  def __init__(self, config_path: str = "configs/config.yaml"): 
    self.config = load_config(config_path)
    self.simulator = None 
    self._initialized = False 

  def __call__(self, genomes: list) -> list: 
    """Evaluate a batch of genomes, return fitness values"""
    robots = []
    valid_indices = []
    for i, genome in enumerate(genomes): 
      robot = genome_to_robot(genome)
      if robot is not None: 
        robots.append(robot)
        valid_indices.append(i)

    if not robots: 
      return [0.0] * len(genomes)
    
    # Get max dimensions for simulator allocation 
    max_masses = max(r["n_masses"] for r in robots)
    max_springs = max(r["n_springs"] for r in robots)

    # Update config and reinitialize simulator if needed
    self.config["simulator"]["n_sims"] = len(robots)
    self.config["simulator"]["n_masses"] = max_masses
    self.config["simulator"]["n_springs"] = max_springs

    self.simulator = Simulator(
      sim_config=self.config["simulator"],
      taichi_config=self.config["taichi"],
      seed = self.config["seed"],
      needs_grad=True
    )

    # Extract masses and springs 
    masses = [r["masses"] for r in robots]
    springs = [r["springs"] for r in robots ]

    # Initialize and train 
    self.simulator.initialize(masses, springs)
    fitness_history = self.simulator.train()

    final_fitness = fitness_history[:, -1]

    # Map back to original genome indices 
    results = [0.0] * len(genomes)
    for i, valid_idx in enumerate(valid_indices): 
      results[valid_idx] = float(final_fitness[i])

    return results 