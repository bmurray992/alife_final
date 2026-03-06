from abc import ABC, abstractmethod

class Genome(ABC):
  """Every genome implements this interface"""

  @abstractmethod
  def mutate(self) -> 'Genome':
    # Return a NEW genome (copy + mutation) - don't modify self
    pass

  @abstractmethod
  def crossover(self, other: 'Genome') -> 'Genome':
    # Return a child genome combining self with the other
    # Can implement different versions of crossover
    pass

  @abstractmethod
  def to_mask(self, dim=8):
    # Convert genome to an DIMxDIM binary voxel mask
    # Return None if genome produces invalid/empty morphology
    pass

  @abstractmethod
  def copy(self) -> 'Genome':
    # Deep copy of the genome
    pass

  @abstractmethod
  def to_dict(self) -> dict:
    # Turn the genome to a dict for easier saving
    pass

  @classmethod
  @abstractmethod
  def from_dict(cls, data: dict) -> 'Genome':
    # Return the dict to genome shape
    pass

  @abstractmethod
  def distance(self, other: 'Genome') -> float:
    # Genetic distance/difference metric for diversity
    # Can be as simple as: count of differing / total
    pass
