import numpy as np
import math 
from copy import deepcopy
from .base import Genome

# ------ Activation Functions -------
def identity(x):
  return x

def sigmoid(x):
  return 1.0 / (1.0 + math.exp(-max(-60, min(60, x))))

def tanh_act(x):
  return math.tanh(x)

def sin_act(x):
  return math.sin(x)

def cos_act(x):
  return math.cos(x)

def gaussian(x):
  return math.exp(-x**2)

def abs_act(x):
  return abs(x)

def step(x):
  return 1.0 if x > 0 else 0.0

ACTIVATIONS = {
  0: identity,
  1: sigmoid,
  2: tanh_act,
  3: sin_act,
  4: cos_act,
  5: gaussian,
  6: abs_act,
  7: step
}

# Node IDs: 0=x, 1=y, 2=distance 3= bias 4=output
INPUT_NODE_IDS = [0, 1, 2, 3]
OUTPUT_NODE_ID = 4

# --- Innovation counter (global for NEAT-style tracking) ---
_innovation_counter = 0

def get_next_innovation():
  global _innovation_counter
  _innovation_counter += 1
  return _innovation_counter

# --- Data Structurs ---
class Node: 
  def __init__(self, node_id: int, activation_fn: int, layer: int):
    """
    node_id: unique identifier
    activation_fn: index into ACTIVATIONS dict
    layer: 0 for input, 1+=hidden, -1=output for topological ordering
    """
    self.id = node_id
    self.activation_fn = activation_fn
    self.layer = layer

class Connection: 
  def __init__(self, src: int, dst: int, weight: float, enabled: bool, innovation: int):
    """
    src: source node id
    dst: destination node id
    weight: connection weight
    enabled: whether this connection is active
    innovation: unique innovation number for tracking historical origin
    """
    self.src = src
    self.dst = dst
    self.weight = weight
    self.enabled = enabled
    self.innovation = innovation


class CPPNGenome(Genome):
  def __init__(self):
    self.nodes = []
    self.connections = []
    self.next_node_id = 5 # Start after input and output nodes
    # Initialize input nodes
    for i in range(4):
      self.nodes.append(Node(node_id=i, activation_fn=0, layer=0)) # Identity for inputs
    # Initialize output node
    self.nodes.append(Node(node_id=OUTPUT_NODE_ID, activation_fn=1, layer=-1)) #Sigmoid for output
    for i in range(4):
      self.connections.append(Connection(src=i, dst=OUTPUT_NODE_ID, weight=np.random.uniform(-1, 1), enabled=True, innovation=get_next_innovation()))

  def query(self, x: float, y: float, dim: int=8) -> float: 
    """
    Evaluate the CPPN for given position (x,y)
    Return the output node's value
    """
    # Step 1 - Normalize inputs to [-1, 1]
    nx = (x - dim / 2) / (dim / 2)
    ny = (y - dim / 2) / (dim / 2)
    d = math.sqrt(nx**2 + ny**2)
    bias = 1.0

    # Step 2 - Initialize node values dict
    node_values = {
      0: nx, 
      1: ny,
      2: d,
      3: bias
    }

    # Step 3 - Topological sort using Kahn's algorithm
    # Build adjacency and in-degree for enabled connections only
    in_degree = {n.id: 0 for n in self.nodes}
    adj = {n.id: [] for n in self.nodes}
    for conn in self.connections:
      if conn.enabled:
        adj[conn.src].append(conn.dst)
        in_degree[conn.dst] += 1

    # Start with nodes that have no dependencies (inputs have in_degree 0)
    queue = [n.id for n in self.nodes if in_degree[n.id] == 0]
    sorted_ids = []
    while queue:
      node_id = queue.pop(0)
      sorted_ids.append(node_id)
      for neighbor in adj[node_id]:
        in_degree[neighbor] -= 1
        if in_degree[neighbor] == 0:
          queue.append(neighbor)

    # Step 4 - Compute node values in topological order
    for node_id in sorted_ids:
      if node_id in node_values:  # Inputs are already set
        continue
      input_sum = 0.0
      for conn in self.connections:
        if conn.dst == node_id and conn.enabled:
          input_sum += node_values[conn.src] * conn.weight
      node = next(n for n in self.nodes if n.id == node_id)
      node_values[node_id] = ACTIVATIONS[node.activation_fn](input_sum)
    return node_values.get(OUTPUT_NODE_ID, 0.0)
  
  def to_mask(self, dim: int=8):
    """
    Generate a binary massk by querying all grid positions 
    Return None if the mask is empty after connectivity filtering
    """
    from scipy import ndimage

    mask = np.zeros((dim, dim), dtype=int)

    for row in range(dim):
      for col in range(dim):
        output = self.query(col, row, dim)
        # Use 0.5 threshold since output node uses sigmoid (0-1 range)
        mask[row, col] = 1 if output > 0.5 else 0 

    # Keep only the largest connected component to ensure connectivity
    labeled_mask, num_features = ndimage.label(mask)
    if num_features == 0:
      return None
    
    component_sizes = ndimage.sum(mask, labeled_mask, range(1, num_features + 1))
                                  
    largest = np.argmax(component_sizes) + 1
    mask = (labeled_mask == largest).astype(int)
    
    if mask.sum() == 0:
      return None
    return mask
    
  def copy(self) -> 'CPPNGenome':
    new_genome = CPPNGenome.__new__(CPPNGenome)
    new_genome.nodes = deepcopy(self.nodes)
    new_genome.connections = deepcopy(self.connections)
    new_genome.next_node_id = self.next_node_id
    return new_genome
  
  # Placehold methods for mutation and crossover - to be implemented in the future
  def mutate(self) -> 'CPPNGenome':
    # Implement mutation logic (add node, add connection, weight mutation, etc.)
    import random 
    child = self.copy()

    for conn in child.connections:
      if random.random() < 0.8: 
        if np.random.rand() < 0.9:
          conn.weight += random.gauss(0, 0.3) # Perturb weight
        else:
          conn.weight = np.random.uniform(-1, 1) # Assign new weight

      # Keep weights within [-2, 2] 
      conn.weight = max(-2, min(2, conn.weight))

    if random.random() < 0.1: # Add connection
      child._mutate_add_connection()

    if random.random() < 0.05: # Add node
      child._mutate_add_node()

    if random.random() < 0.03 and child.connections: # Toggle connection 
      conn = random.choice(child.connections)
      conn.enabled = not conn.enabled

    if random.random() < 0.02: # Change activation 
      hidden = [n for n in child.nodes if n.layer > 0]
      if hidden: 
        node = random.choice(hidden)
        node.activation_fn = random.randint(0,7)

    return child

  def _mutate_add_connection(self): 
    """Add a connection between two unconnected nodes"""
    import random 
    # Valid source nodes - inputs or hidden, no output
    sources = [n for n in self.nodes if n.layer != -1]
    # Get valid destinations hidden or output not input
    dests = [n for n in self.nodes if n.layer != 0]

    # Find a pair that isn't already connected 
    for _ in range(20): # 20 trys 
      src = random.choice(sources)
      dst = random.choice(dests)

      if src.layer >= dst.layer and dst.layer != -1: 
        continue # Would create a cycle

      exists = any(c.src == src.id and c.dst == dst.id for c in self.connections)

      if not exists: 
        self.connections.append(Connection(src=src.id, dst=dst.id, weight=random.uniform(-1,1), enabled=True, innovation=get_next_innovation()))
        return
      
  def _mutate_add_node(self): 
    """Split an existing connection with a node"""
    import random 
    enabled = [c for c in self.connections if c.enabled]
    if not enabled: 
      return 
    conn = random.choice(enabled)
    conn.enabled = False # Disable old connection 

    # Create new node
    new_node_id = self.next_node_id
    self.next_node_id += 1
    src_layer = next(n.layer for n in self.nodes if n.id == conn.src)
    new_layer = src_layer + 1
    self.nodes.append(Node(new_node_id, random.randint(0,7), new_layer))

    # Add two new connections: src -> new -> dst
    self.connections.append(Connection(conn.src, new_node_id, 1.0, True, get_next_innovation()))
    self.connections.append(Connection(new_node_id, conn.dst, conn.weight, True, get_next_innovation()))

  
  def crossover(self, other: 'CPPNGenome') -> 'CPPNGenome':
    """
    NEAT-style crossover. Assumes self is the more fit parent.
     - Matching genes (same innovation): randomly pick from either parent
      - Disjoint/excess genes: take from more fit parent(self)
    """
    import random 
    child = CPPNGenome.__new__(CPPNGenome)
    child.nodes = []
    child.connections = []

    # Build innovation -> connection maps 
    self_conns = {c.innovation: c for c in self.connections}
    other_conns = {c.innovation: c for c in other.connections}

    # All innovations from both parents
    all_innovations = set(self_conns.keys()) | set(other_conns.keys())

    for innov in all_innovations: 
      if innov in self_conns and innov in other_conns: 
        # Matching gene
        conn = random.choice([self_conns[innov], other_conns[innov]])
      elif innov in self_conns: 
        # Disjoint/excess from fitter parent (self)
        conn = self_conns[innov]
      else: 
        # Skip genes only in less fit parent 
        continue 

      # Deep copy the connection 
      child.connections.append(Connection(
        conn.src, conn.dst, conn.weight, conn.enabled, conn.innovation
      ))

    needed_nodes = set()
    for c in child.connections: 
      needed_nodes.add(c.src)
      needed_nodes.add(c.dst)

    for node in self.nodes: # Copy nodes from self fitter parent 
      if node.id in needed_nodes: 
        child.nodes.append(Node(node.id, node.activation_fn, node.layer))
        needed_nodes.discard(node.id)

    for node in other.nodes: # If any nodes missing from other parents genes get from other
      if node.id in needed_nodes: 
        child.nodes.append(Node(node.id, node.activation_fn, node.layer))
        needed_nodes.discard(node.id)

    child.next_node_id = max(n.id for n in child.nodes) + 1
    return child


    
    

  def to_dict(self) -> dict:
    return {
      'nodes': [{'node_id': n.id, 'activation_fn': n.activation_fn, 'layer': n.layer} for n in self.nodes],
      'connections': [{'src': c.src, 'dst': c.dst, 'weight': c.weight, 'enabled': c.enabled, 'innovation': c.innovation} for c in self.connections],
      'next_node_id': self.next_node_id
    }
  
  @classmethod
  def from_dict(cls, data: dict) -> 'CPPNGenome':
    new_genome = cls.__new__(cls)
    new_genome.nodes = [Node(**n) for n in data['nodes']]
    new_genome.connections = [Connection(**c) for c in data['connections']]
    new_genome.next_node_id = data['next_node_id']
    return new_genome
  
  def distance(self, other: 'CPPNGenome') -> float:
    # Implement distance metric for speciation (e.g., based on matching/mismatching genes)
    matching = 0
    weight_diff = 0.0
    innovations_self = {c.innovation: c for c in self.connections}
    innovations_other = {c.innovation: c for c in other.connections}
    for innov in innovations_self:
      if innov in innovations_other:
        matching += 1
        weight_diff += abs(innovations_self[innov].weight - innovations_other[innov].weight)
    if matching == 0:
      return float('inf')
    return weight_diff / matching 

  