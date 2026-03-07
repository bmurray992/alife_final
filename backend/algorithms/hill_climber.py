from typing import List, Optional
from .base import EvolutionAlgorithm

class ParallelHillClimber(EvolutionAlgorithm):
  """
  Parallel Hill Climber: N independent lineages, each doing one hill climbing
  Each generation: mutate parent -> evaluate -> keep better one.
  """

  def __init__(self, population_size: int, genome_class, evaluator):
    super().__init__(population_size, genome_class, evaluator)
    self.parents = []
    self.fitnesses = []

  def initialize(self, seed_genomes: Optional[List] = None):
    """Create initial population, optionally from seed genomes"""
    if seed_genomes and len(seed_genomes) > 0:
      # Use seed genomes (with mutations for diversity)
      self.parents = []
      for i in range(self.population_size):
        if i < len(seed_genomes):
          # Use seed genome with mutation
          self.parents.append(seed_genomes[i].copy().mutate())
        else:
          # Fill remaining with random
          self.parents.append(self.genome_class())
    else:
      # Random initialization
      self.parents = [self.genome_class() for _ in range(self.population_size)]

    self.fitnesses = self.evaluator(self.parents)
    self._update_best()

  def get_population(self) -> List:
    """Return current population"""
    return self.parents

  def get_fitnesses(self) -> List[float]:
    """Return current fitness values"""
    return self.fitnesses

  def step(self):
    """One generation: mutate each parent, keep better"""
    # Create children by mutation 
    children = [p.mutate() for p in self.parents]

    # Evaluate children
    child_fitnesses = self.evaluator(children)

    # For each lineage, keep the better one 
    improvements = 0
    for i in range(self.population_size):
      if child_fitnesses[i] > self.fitnesses[i]: 
        self.parents[i] = children[i]
        self.fitnesses[i] = child_fitnesses[i]
        improvements += 1

    self._update_best()
    self.generation += 1

    return {
      'generation': self.generation, 
      'best_fitness': self.best_fitness,
      'mean_fitness': sum(self.fitnesses) / len(self.fitnesses),
      'improvements': improvements
    }
  
  def _update_best(self):
    """Track the best genome overall"""
    for i, f in enumerate(self.fitnesses): 
      if f > self.best_fitness: 
        self.best_fitness = f
        self.best_genome = self.parents[i].copy()

