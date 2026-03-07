# backend/algorithms/afpo.py
import random
from typing import List, Optional
from .base import EvolutionAlgorithm

class AFPO(EvolutionAlgorithm):
  """
  Age-Fitness Pareto Optimization
  Maintains diversity by treating age and fitness as competing objectives.
  Younger individuals get a chance even if less fit
  """
  def __init__(self, population_size: int, genome_class, evaluator):
    super().__init__(population_size, genome_class, evaluator)
    self.population = []
    self.fitnesses = []
    self.ages = []

  def initialize(self, seed_genomes: Optional[List] = None):
    """Create initial population, optionally from seed genomes (all age 0)"""
    if seed_genomes and len(seed_genomes) > 0:
      # Use seed genomes
      self.population = []
      for i in range(self.population_size):
        if i < len(seed_genomes):
          # Use seed genome with mutation for diversity
          self.population.append(seed_genomes[i].copy().mutate())
        else:
          # Fill remaining with random
          self.population.append(self.genome_class())
    else:
      # Random initialization
      self.population = [self.genome_class() for _ in range(self.population_size)]

    self.fitnesses = self.evaluator(self.population)
    self.ages = [0] * self.population_size
    self._update_best()

  def get_population(self) -> List:
    """Return current population"""
    return self.population

  def get_fitnesses(self) -> List[float]:
    """Return current fitness values"""
    return self.fitnesses

  def _dominates(self, i: int, j: int) -> bool:
    """
    Returns True if individual i Pareto-dominates individual j.
    Domination: i is better in at least one objective and not worse in any.
    Objectives: maximize fitness, minimize age
    """
    dominated_i = self.fitnesses[i] >= self.fitnesses[j] and self.ages[i] <= self.ages[j]
    strictly_better = self.fitnesses[i] > self.fitnesses[j] or self.ages[i] < self.ages[j]

    return dominated_i and strictly_better
  
  def _get_pareto_front(self) -> list: 
    """Return indices of non-dominated individuals"""
    n = len(self.population)
    dominated = [False] * n
    for i in range(n): 
      for j in range(n): 
        if i != j and self._dominates(j, i): 
          dominated[i] = True
          break

    return [i for i in range(n) if not dominated[i]]
  
  def step(self): 
    """One generation of AFPO"""
    # Age everyone
    self.ages = [a + 1 for a in self.ages]

    # Add one new random individual (age 0)
    new_individual = self.genome_class()
    self.population.append(new_individual)
    self.ages.append(0)

    # Create offspring from random parent also age 0
    parent_idx = random.randint(0, len(self.population) - 2) # Exclude newest added one 
    child = self.population[parent_idx].mutate()
    self.population.append(child)
    self.ages.append(0)

    # Evaluate new individuals
    new_fitnesses = self.evaluator([new_individual, child])
    self.fitnesses.extend(new_fitnesses)

    # Remove dominated individuals until back to population_size
    while len(self.population) > self.population_size: 
      # Find dominated individuals - not on Pareto front 
      pareto_front = set(self._get_pareto_front())
      dominated = [i for i in range(len(self.population)) if i not in pareto_front]

      if dominated: 
        # Remove a random dominated individual
        to_remove = random.choice(dominated)

      else: 
        # Everyone is non-dominated - remove oldest
        to_remove = max(range(len(self.population)), key=lambda i: self.ages[i])

      self.population.pop(to_remove)
      self.fitnesses.pop(to_remove)
      self.ages.pop(to_remove)

    self._update_best()
    self.generation += 1

    return { 
      'generation': self.generation, 
      'best_fitness': self.best_fitness,
      'mean_fitness': sum(self.fitnesses) / len(self.fitnesses),
      'mean_age': sum(self.ages) / len(self.ages),
      'pareto_size': len(self._get_pareto_front())
    }

  def _update_best(self):
    """Track best genome overall"""
    for i, f in enumerate(self.fitnesses): 
      if f > self.best_fitness: 
        self.best_fitness = f
        self.best_genome = self.population[i].copy()
