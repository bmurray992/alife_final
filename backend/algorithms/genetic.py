# backend/algorithms/genetic.py
import random
from typing import List, Optional
from .base import EvolutionAlgorithm

class GeneticAlgorithm(EvolutionAlgorithm):
  """
  Standard genetic algorithm with tournament selection and crossover.
  """

  def __init__(self, population_size: int, genome_class, evaluator, tournament_size: int=3, crossover_rate: float=0.7, elitism: int=2):
    super().__init__(population_size, genome_class, evaluator)
    self.tournament_size = tournament_size
    self.crossover_rate = crossover_rate
    self.elitism = elitism  # Num best individuals to keep unchanged
    self.population = []
    self.fitnesses = []

  def initialize(self, seed_genomes: Optional[List] = None):
    """Create initial population, optionally from seed genomes"""
    if seed_genomes and len(seed_genomes) > 0:
      # Use seed genomes
      self.population = []
      for i in range(self.population_size):
        if i < len(seed_genomes):
          # Use seed genome (copy to avoid shared references)
          self.population.append(seed_genomes[i].copy())
        else:
          # Fill remaining with random
          self.population.append(self.genome_class())
    else:
      # Random initialization
      self.population = [self.genome_class() for _ in range(self.population_size)]

    self.fitnesses = self.evaluator(self.population)
    self._update_best()

  def get_population(self) -> List:
    """Return current population"""
    return self.population

  def get_fitnesses(self) -> List[float]:
    """Return current fitness values"""
    return self.fitnesses

  def _tournament_selection(self) -> int:
    """Select individual via tournament selection, return index"""
    candidates = random.sample(range(len(self.population)), self.tournament_size)
    winner = max(candidates, key=lambda i: self.fitnesses[i])
    return winner

  def step(self):
    """One generation of GA"""
    # Sort population by fitness (for elitism)
    sorted_indices = sorted(range(len(self.population)),
                            key=lambda i: self.fitnesses[i], reverse=True)
    new_population = []

    # Elitism: keep best individuals unchanged
    for i in range(self.elitism):
      new_population.append(self.population[sorted_indices[i]].copy())

    # Fill rest of population with offspring
    while len(new_population) < self.population_size:
      # Select parents
      parent1_idx = self._tournament_selection()
      parent2_idx = self._tournament_selection()
      parent1 = self.population[parent1_idx]
      parent2 = self.population[parent2_idx]

      # Crossover
      if random.random() < self.crossover_rate:
        child = parent1.crossover(parent2)
      else:
        child = parent1.copy()

      # Mutation
      child = child.mutate()
      new_population.append(child)

    # Evaluate new population
    self.population = new_population
    self.fitnesses = self.evaluator(self.population)
    self._update_best()
    self.generation += 1

    return {
      'generation': self.generation,
      'best_fitness': self.best_fitness,
      'mean_fitness': sum(self.fitnesses) / len(self.fitnesses),
      'max_fitness': max(self.fitnesses),
      'min_fitness': min(self.fitnesses)
    }

  def _update_best(self):
    """Track best overall genome"""
    for i, f in enumerate(self.fitnesses):
      if f > self.best_fitness:
        self.best_fitness = f
        self.best_genome = self.population[i].copy()