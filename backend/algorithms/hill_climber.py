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

  def initialize(self):
    """Create initial random population"""
    self.parents = [self.genome_class() for _ in range(self.population_size)]
    self.fitnesses = self.evaluator(self.parents)
    self._update_best()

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

