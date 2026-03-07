# backend/algorithms/base.py
from abc import ABC, abstractmethod
from typing import List, Optional

class EvolutionAlgorithm(ABC):
  """Base class for all evolution algorithms"""

  def __init__(self, population_size: int, genome_class, evaluator):
    """
    population_size: number of individuals
    genome_class: the Genome class to use
    evaluator: function that takes list of genomes and returns list of fitness values
    """
    self.population_size = population_size
    self.genome_class = genome_class
    self.evaluator = evaluator
    self.generation = 0
    self.best_fitness = float('-inf')
    self.best_genome = None
    self.history = []  # list of (generation, best_fitness)

  @abstractmethod
  def initialize(self, seed_genomes: Optional[List] = None):
    """
    Initialize the population.
    If seed_genomes is provided, use them as starting population.
    """
    pass

  @abstractmethod
  def step(self):
    """Run one generation of the algorithm: selection, reproduction, mutation, evaluation"""
    pass

  @abstractmethod
  def get_population(self) -> List:
    """Return current population as list of genomes"""
    pass

  @abstractmethod
  def get_fitnesses(self) -> List[float]:
    """Return fitness values for current population"""
    pass

  def run(self, num_generations: int, callback=None):
    """Run evolution for N generations"""
    self.initialize()
    for gen in range(num_generations):
      stats = self.step()
      self.history.append(stats)
      if callback:
        callback(gen, stats)
    return self.history
