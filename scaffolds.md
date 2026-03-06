# Week 0: Setup & Project Structure

## Directory Setup

```
evosim/
├── backend/
│   ├── algorithms/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── hill_climber.py
│   │   ├── genetic.py
│   │   ├── afpo.py
│   │   └── pipeline.py
│   ├── genome/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── cppn.py
│   │   └── direct.py
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── simulator.py      ← existing, will modify
│   │   ├── robot.py           ← existing, will modify
│   │   ├── visualizer.py      ← existing, keep as-is for now
│   │   └── utils.py           ← existing
│   ├── experiments/           ← output dir, git-ignored
│   ├── configs/
│   │   ├── phc_only.yaml
│   │   ├── ga_basic.yaml
│   │   ├── afpo_basic.yaml
│   │   ├── phc_then_ga.yaml
│   │   └── phc_then_afpo.yaml
│   ├── api.py
│   ├── logger.py
│   └── run_experiment.py
├── frontend/                  ← React app (Week 3-4)
└── README.md
```

## Verify Baseline

```
# Terminal commands — just confirm everything works before touching anything

conda activate alife-sim
cd ALife-Sim/

# Run the original training
python run.py --config config.yaml
# Expected: prints training progress, saves robot_0.npy, robot_1.npy, robot_2.npy

# Visualize a saved robot
python visualizer.py --robot robot_0.npy
# Expected: opens browser at localhost:5005, shows animated robot

# If both work, copy files into new structure:
# simulator.py, robot.py, visualizer.py, utils.py, config.yaml → backend/simulation/
```
# Week 1: The Genome

---

## genome/base.py — Abstract Genome Interface

```
class Genome (abstract):
    """Every genome type implements this interface."""

    mutate() → Genome
        # return a NEW genome (copy + mutate), don't modify self

    crossover(other: Genome) → Genome
        # return a child genome combining self and other
        # (optional — can raise NotImplementedError initially)

    to_mask(dim=8) → 2D array or None
        # convert genome to an 8×8 binary voxel mask
        # return None if genome produces invalid/empty morphology

    copy() → Genome
        # deep copy

    to_dict() → dict
        # serialize for saving to disk

    from_dict(data) → Genome  (class method)
        # deserialize from saved data

    distance(other: Genome) → float
        # genetic distance metric (for diversity measurement)
        # can be simple: count differing connections / total connections
```

---

## genome/cppn.py — CPPN Genome

```
# --- Constants ---

ACTIVATIONS = {
    0: identity,     # f(x) = x
    1: sin,
    2: cos,
    3: gaussian,     # f(x) = exp(-x^2)
    4: sigmoid,      # f(x) = 1 / (1 + exp(-x))
    5: tanh,
    6: abs,
    7: step,         # f(x) = 1 if x > 0 else 0
}

INPUT_NODES  = [0, 1, 2, 3]   # x, y, distance_from_center, bias
OUTPUT_NODES = [4]              # presence (>0 = filled)

# --- Innovation Counter ---
# Global counter for NEAT-style gene tracking
# Every new connection gets a unique innovation number
# This is what makes crossover alignment possible later

innovation_counter = 0

get_next_innovation() → int:
    global innovation_counter
    innovation_counter += 1
    return innovation_counter


# --- Data Structures ---

Node:
    id: int
    activation_fn: int          # index into ACTIVATIONS
    layer: int                  # 0=input, 1+=hidden, -1=output
                                # used to ensure feed-forward order

Connection:
    src: int                    # source node id
    dst: int                    # destination node id
    weight: float
    enabled: bool
    innovation: int             # unique ID for crossover alignment


# --- CPPNGenome Class ---

class CPPNGenome(Genome):

    __init__():
        self.nodes = []
        self.connections = []
        # Start with: 4 input nodes + 1 output node
        # Add a few random direct connections (input → output)
        create input nodes 0-3 (x, y, d, bias) with identity activation
        create output node 4 with sigmoid activation
        for each input node:
            add Connection(src=input, dst=output, weight=random_uniform(-1,1),
                          enabled=True, innovation=get_next_innovation())

    # --- Core: Evaluate the network at a point ---

    query(x, y) → float:
        # Normalize inputs
        nx = (x - dim/2) / (dim/2)            # [-1, 1]
        ny = (y - dim/2) / (dim/2)            # [-1, 1]
        d  = sqrt(nx^2 + ny^2)                 # distance from center
        bias = 1.0

        # Set input node values
        node_values = {}
        node_values[0] = nx
        node_values[1] = ny
        node_values[2] = d
        node_values[3] = bias

        # Forward pass in topological order
        # (nodes sorted by layer, inputs first, output last)
        for node in sorted_by_layer(self.nodes):
            if node is input: continue         # already set

            # Sum weighted inputs from enabled connections
            incoming_sum = 0.0
            for conn in self.connections:
                if conn.dst == node.id and conn.enabled:
                    incoming_sum += conn.weight * node_values[conn.src]

            # Apply activation
            node_values[node.id] = ACTIVATIONS[node.activation_fn](incoming_sum)

        return node_values[OUTPUT_NODES[0]]


    # --- Convert to morphology ---

    to_mask(dim=8) → 2D array or None:
        mask = empty 2D array (dim × dim)
        for row in range(dim):
            for col in range(dim):
                output = self.query(col, row)  # note: x=col, y=row
                mask[row, col] = 1 if output > 0.0 else 0

        # Enforce connectivity (reuse from robot.py)
        mask = largest_connected_component(mask)

        if mask.sum() == 0:
            return None    # invalid genome, empty creature
        return mask


    # --- Mutation operators ---

    mutate() → CPPNGenome:
        child = self.copy()
        # Pick ONE mutation type based on weighted probabilities
        roll = random()

        if roll < 0.80:
            child._mutate_weights()
        elif roll < 0.85:
            child._mutate_add_connection()
        elif roll < 0.88:
            child._mutate_add_node()
        elif roll < 0.93:
            child._mutate_toggle_connection()
        else:
            child._mutate_activation()

        return child

    _mutate_weights():
        # For each connection, with some probability:
        for conn in self.connections:
            if random() < 0.9:              # 90% chance to perturb each weight
                conn.weight += gaussian(0, 0.3)
            else:
                conn.weight = random_uniform(-2, 2)   # 10% full reset
        # Clamp weights to [-4, 4] for stability

    _mutate_add_connection():
        # Pick two random nodes (src, dst) that aren't already connected
        # src must be in a lower layer than dst (feed-forward constraint)
        # If valid pair found:
        #   add Connection(src, dst, random weight, enabled, new innovation)
        # If no valid pair exists after N tries, skip

        for attempt in range(20):
            src = random_choice(self.nodes)
            dst = random_choice(self.nodes where layer > src.layer)
            if no existing connection from src to dst:
                add new Connection
                break

    _mutate_add_node():
        # Pick a random ENABLED connection
        # Disable it
        # Create new node with random activation function
        #   layer = (src.layer + dst.layer) / 2  (or src.layer + 1)
        # Add two new connections:
        #   old_src → new_node (weight = 1.0)
        #   new_node → old_dst (weight = old_connection.weight)
        # This preserves the network's existing behavior initially

        enabled_connections = [c for c in self.connections if c.enabled]
        if empty: return

        conn = random_choice(enabled_connections)
        conn.enabled = False

        new_node = Node(id=next_id(), activation=random_choice(ACTIVATIONS), layer=...)
        self.nodes.append(new_node)

        self.connections.append(Connection(conn.src, new_node.id, 1.0, True, new_innovation))
        self.connections.append(Connection(new_node.id, conn.dst, conn.weight, True, new_innovation))

    _mutate_toggle_connection():
        # Pick random connection, flip enabled/disabled
        conn = random_choice(self.connections)
        conn.enabled = not conn.enabled

    _mutate_activation():
        # Pick a random HIDDEN node (not input or output)
        # Change its activation function to a random different one
        hidden = [n for n in self.nodes if n.layer not in (0, -1)]
        if empty: return
        node = random_choice(hidden)
        node.activation_fn = random_choice(ACTIVATIONS, exclude=node.activation_fn)


    # --- Crossover (implement LATER — skip for Week 1) ---

    crossover(other) → CPPNGenome:
        raise NotImplementedError("Mutation-only for now")


    # --- Utility ---

    copy() → CPPNGenome:
        # deep copy all nodes and connections

    to_dict() → dict:
        return {
            "type": "cppn",
            "nodes": [(n.id, n.activation_fn, n.layer) for n in self.nodes],
            "connections": [(c.src, c.dst, c.weight, c.enabled, c.innovation)
                           for c in self.connections]
        }

    from_dict(data) → CPPNGenome:  (classmethod)
        # reconstruct from dict

    distance(other) → float:
        # Count matching vs disjoint connections by innovation number
        # Weight by average weight difference of matching connections
        # This is the NEAT compatibility distance
        my_innovations = {c.innovation for c in self.connections}
        other_innovations = {c.innovation for c in other.connections}
        matching = my_innovations & other_innovations
        disjoint = (my_innovations | other_innovations) - matching
        return len(disjoint) / max(len(self.connections), len(other.connections), 1)
```

---

## genome/direct.py — Fallback Direct Mask Genome

```
# Much simpler genome — just the raw 8×8 binary grid
# Use this if CPPN is giving you trouble

class DirectGenome(Genome):

    __init__(mask=None):
        if mask is None:
            # random mask, same as original sample_mask()
            self.mask = random_binary_grid(8, 8, p=0.55)
            self.mask = largest_connected_component(self.mask)
        else:
            self.mask = mask.copy()

    to_mask(dim=8) → 2D array or None:
        if self.mask.sum() == 0: return None
        return self.mask

    mutate() → DirectGenome:
        child = self.copy()
        # Flip 1-3 random cells
        n_flips = random_choice([1, 1, 1, 2, 2, 3])  # bias toward small changes
        for _ in range(n_flips):
            row, col = random cell
            child.mask[row, col] = 1 - child.mask[row, col]

        # Re-enforce connectivity
        child.mask = largest_connected_component(child.mask)
        if child.mask.sum() == 0:
            return self.copy()  # mutation killed it, return parent unchanged
        return child

    crossover(other) → DirectGenome:
        # Simple: random row-wise or column-wise split
        split = random_int(1, 7)
        child_mask = empty(8, 8)
        child_mask[:split, :] = self.mask[:split, :]
        child_mask[split:, :] = other.mask[split:, :]
        child_mask = largest_connected_component(child_mask)
        if child_mask.sum() == 0:
            return self.copy()  # bad crossover, return parent
        return DirectGenome(child_mask)

    distance(other) → float:
        # Hamming distance normalized
        return (self.mask != other.mask).sum() / 64.0

    copy() → DirectGenome:
        return DirectGenome(self.mask.copy())

    to_dict() → dict:
        return {"type": "direct", "mask": self.mask.tolist()}

    from_dict(data) → DirectGenome:
        return DirectGenome(np.array(data["mask"]))
```

---

## simulation/robot.py — Additions

```
# KEEP all existing code. ADD these new functions.

def sample_robot_from_genome(genome):
    """Create a robot from any Genome object."""
    mask = genome.to_mask(dim=MASK_DIM)
    if mask is None:
        return None                          # invalid morphology

    robot = mask_to_robot(mask)              # existing function — unchanged
    robot["masses"] = robot["masses"] * SCALE
    robot["genome"] = genome                 # attach for later retrieval
    robot["mask"] = mask                     # useful for visualization
    return robot


def robot_from_dict(data):
    """Reconstruct a saved robot. Load genome if present."""
    robot = {
        "n_masses": data["n_masses"],
        "n_springs": data["n_springs"],
        "masses": np.array(data["masses"]),
        "springs": np.array(data["springs"]),
    }
    if "genome" in data:
        if data["genome"]["type"] == "cppn":
            robot["genome"] = CPPNGenome.from_dict(data["genome"])
        elif data["genome"]["type"] == "direct":
            robot["genome"] = DirectGenome.from_dict(data["genome"])
    if "mask" in data:
        robot["mask"] = np.array(data["mask"])
    return robot
```

---

## simulation/simulator.py — Additions

```
# KEEP all existing code. ADD this method to the Simulator class.

def evaluate_only(self, robot_index=None):
    """Run forward simulation and return fitness. No gradients."""
    # If robot_index specified, only evaluate that one
    # Otherwise evaluate all loaded robots

    self.reinitialize_robots()               # reset positions/velocities
    self.forward()                           # run physics + neural network
    self.compute_loss()                      # compute COM displacement

    # Extract fitness values as numpy
    if robot_index is not None:
        return -self.loss[robot_index]       # negate: loss is negative displacement
                                             # we want fitness = positive = moved further
    else:
        losses = np.zeros(self.n_sims)
        for i in range(self.n_sims):
            losses[i] = -self.loss[i]        # taichi field → numpy
        return losses


def evaluate_with_trajectory(self, robot_index=0):
    """Run forward and capture full position history for replay."""
    self.reinitialize_robots()
    self.forward()
    self.compute_loss()

    # Extract trajectory: positions at every timestep
    n_masses = self.n_masses[robot_index]     # actual mass count for this robot
    steps = self.sim_steps

    positions = np.zeros((steps + 1, n_masses, 2))
    activations = np.zeros((steps, self.n_springs[robot_index]))

    for t in range(steps + 1):
        for m in range(n_masses):
            positions[t, m, 0] = self.x[robot_index, t, m][0]
            positions[t, m, 1] = self.x[robot_index, t, m][1]

    for t in range(steps):
        for s in range(self.n_springs[robot_index]):
            activations[t, s] = self.act[robot_index, t, s]

    fitness = -self.loss[robot_index]

    return {
        "positions": positions,
        "activations": activations,
        "fitness": fitness,
    }
```

---

## Week 1 Sanity Checks

```
# test_cppn.py — run these to validate your genome

# Test 1: Can we create genomes and produce masks?
for i in range(20):
    genome = CPPNGenome()
    mask = genome.to_mask()
    print(f"Genome {i}: {mask.sum() if mask is not None else 'INVALID'} voxels")
    # EXPECT: mostly valid, 5-40 voxels, variety of shapes

# Test 2: Does mutation produce gradual change?
genome = CPPNGenome()
for i in range(100):
    genome = genome.mutate()
    if i % 25 == 0:
        mask = genome.to_mask()
        print(f"Step {i}: {mask}")
        # EXPECT: gradual drift, not wild jumps

# Test 3: End-to-end genome → robot → fitness
genome = CPPNGenome()
robot = sample_robot_from_genome(genome)
if robot is not None:
    # Load into simulator and evaluate
    # (requires setting up simulator with correct max dimensions)
    print(f"Robot: {robot['n_masses']} masses, {robot['n_springs']} springs")
    # EXPECT: reasonable numbers, not 0 or maxed out

# Test 4: Direct genome works too (fallback validation)
genome = DirectGenome()
robot = sample_robot_from_genome(genome)
mask = genome.to_mask()
print(f"Direct: {mask.sum()} voxels, {robot['n_masses']} masses")
```
# Week 2: Evolution Runs

---

## algorithms/base.py — Algorithm Interface

```
class Individual:
    """Wrapper around a genome + its evaluation results."""

    __init__(genome, fitness=None, age=0):
        self.genome = genome
        self.fitness = fitness
        self.age = age
        self.id = generate_unique_id()       # uuid or incrementing counter
        self.robot = None                    # cached morphology (set after evaluation)

    to_dict() → dict:
        return {
            "id": self.id,
            "fitness": self.fitness,
            "age": self.age,
            "genome": self.genome.to_dict(),
            "n_masses": self.robot["n_masses"] if self.robot else None,
            "n_springs": self.robot["n_springs"] if self.robot else None,
        }


class AlgorithmRunner (abstract):
    """Every algorithm implements this interface."""

    __init__(config, evaluator, logger):
        # config: algorithm-specific params (pop_size, mutation_rate, etc.)
        # evaluator: object that can evaluate a genome → fitness
        # logger: writes generation data to disk + broadcasts to websocket
        self.config = config
        self.evaluator = evaluator
        self.logger = logger
        self.generation = 0
        self.population = []

    run() → list[Individual]:
        """Run the full algorithm to completion."""
        self.initialize()
        while self.step():
            pass
        return self.population

    initialize():
        """Set up initial population. Override in subclass."""
        abstract

    step() → bool:
        """Run ONE generation. Return False when done."""
        abstract

    seed_population(individuals: list[Individual]):
        """Accept a population from a previous phase (for pipelines)."""
        self.population = individuals
        # re-evaluate if needed (fitnesses may not transfer if sim config changed)

    get_best() → Individual:
        return max(self.population, key=lambda ind: ind.fitness)

    get_population() → list[Individual]:
        return self.population

    get_stats() → dict:
        fitnesses = [ind.fitness for ind in self.population if ind.fitness is not None]
        return {
            "generation": self.generation,
            "pop_size": len(self.population),
            "best_fitness": max(fitnesses) if fitnesses else None,
            "avg_fitness": mean(fitnesses) if fitnesses else None,
            "worst_fitness": min(fitnesses) if fitnesses else None,
        }


class Evaluator:
    """Wraps the simulator to evaluate genomes → fitness.
    Handles batching: evaluates up to n_sims robots in parallel."""

    __init__(sim_config, taichi_config):
        self.sim_config = sim_config
        self.taichi_config = taichi_config
        self.simulator = None                # lazily created
        self.eval_count = 0                  # total evaluations for budget tracking

    evaluate(individual) → float:
        """Evaluate a single individual. Returns fitness."""
        return self.evaluate_batch([individual])[0]

    evaluate_batch(individuals: list[Individual]) → list[float]:
        """Evaluate multiple individuals in parallel using simulator slots."""
        # 1. Build robots from genomes
        robots = []
        valid_indices = []
        for i, ind in enumerate(individuals):
            robot = sample_robot_from_genome(ind.genome)
            if robot is None:
                ind.fitness = -999.0         # penalty for invalid morphology
                ind.robot = None
            else:
                robots.append(robot)
                valid_indices.append(i)
                ind.robot = robot

        if not robots: return [ind.fitness for ind in individuals]

        # 2. Compute max dimensions across this batch
        max_masses = max(r["n_masses"] for r in robots)
        max_springs = max(r["n_springs"] for r in robots)

        # 3. Create/recreate simulator if dimensions changed
        #    (Taichi fields are fixed size — need to reallocate if bigger)
        if (self.simulator is None
            or max_masses > self.current_max_masses
            or max_springs > self.current_max_springs):
            self._create_simulator(len(robots), max_masses, max_springs)

        # 4. Load robots into simulator slots
        for slot, robot in enumerate(robots):
            self.simulator.load_robot(slot, robot)

        # 5. Evaluate
        #    Option A: pure EA — just forward pass
        fitnesses = self.simulator.evaluate_only()

        #    Option B: Lamarckian — run a few gradient steps first
        #    if self.config.nn_training_steps > 0:
        #        self.simulator.train(steps=self.config.nn_training_steps)
        #        fitnesses = self.simulator.evaluate_only()

        # 6. Assign fitnesses back
        for i, slot in enumerate(valid_indices):
            individuals[slot].fitness = fitnesses[i]

        self.eval_count += len(robots)
        return [ind.fitness for ind in individuals]

    _create_simulator(n_sims, max_masses, max_springs):
        # Update config with new dimensions
        # Create fresh Simulator instance
        # Store current_max_masses/springs for comparison
        pass
```

---

## algorithms/hill_climber.py — Parallel Hill Climber

```
class ParallelHillClimber(AlgorithmRunner):

    __init__(config, evaluator, logger):
        super().__init__(config, evaluator, logger)
        self.n_climbers = config["n_climbers"]       # e.g. 20
        self.max_iterations = config["n_iterations"]  # e.g. 100

    initialize():
        # Create random starting population
        for i in range(self.n_climbers):
            genome = create_random_genome(self.config)  # CPPNGenome() or DirectGenome()
            ind = Individual(genome)
            self.population.append(ind)

        # Evaluate initial population
        self.evaluator.evaluate_batch(self.population)

        # Log generation 0
        self.logger.log_generation(self.get_stats())

    step() → bool:
        self.generation += 1

        children = []
        child_indices = []          # which climber each child belongs to

        for i, parent in enumerate(self.population):
            child_genome = parent.genome.mutate()
            child = Individual(child_genome)
            children.append(child)
            child_indices.append(i)

        # Batch evaluate all children at once
        self.evaluator.evaluate_batch(children)

        # Hill climbing: keep child only if strictly better
        improvements = 0
        for child, parent_idx in zip(children, child_indices):
            if child.fitness is not None and child.fitness > self.population[parent_idx].fitness:
                self.population[parent_idx] = child
                improvements += 1

        # Log
        stats = self.get_stats()
        stats["improvements"] = improvements
        self.logger.log_generation(stats)

        return self.generation < self.max_iterations
```

---

## algorithms/genetic.py — Standard Genetic Algorithm

```
class GeneticAlgorithm(AlgorithmRunner):

    __init__(config, evaluator, logger):
        super().__init__(config, evaluator, logger)
        self.pop_size = config["pop_size"]               # e.g. 50
        self.max_generations = config["n_generations"]    # e.g. 300
        self.tournament_size = config.get("tournament_size", 3)
        self.crossover_rate = config.get("crossover_rate", 0.0)
            # NOTE: start at 0.0 (no crossover) until CPPN crossover works
        self.n_elite = config.get("elitism", 2)
        self.genome_type = config.get("genome_type", "cppn")

    initialize():
        for i in range(self.pop_size):
            genome = create_random_genome(self.config)
            self.population.append(Individual(genome))

        self.evaluator.evaluate_batch(self.population)
        self.logger.log_generation(self.get_stats())

    step() → bool:
        self.generation += 1

        # --- Selection ---
        parents = []
        for _ in range(self.pop_size - self.n_elite):
            winner = self._tournament_select()
            parents.append(winner)

        # --- Reproduction ---
        offspring = []
        i = 0
        while len(offspring) < self.pop_size - self.n_elite:
            p1 = parents[i % len(parents)]
            p2 = parents[(i + 1) % len(parents)]

            if random() < self.crossover_rate:
                try:
                    child_genome = p1.genome.crossover(p2.genome)
                except NotImplementedError:
                    child_genome = p1.genome.copy()
            else:
                child_genome = p1.genome.copy()

            # Always mutate
            child_genome = child_genome.mutate()
            offspring.append(Individual(child_genome))
            i += 1

        # --- Evaluate offspring ---
        self.evaluator.evaluate_batch(offspring)

        # --- Replacement with elitism ---
        # Keep top N from old population
        sorted_pop = sorted(self.population, key=lambda x: x.fitness or -9999, reverse=True)
        elites = sorted_pop[:self.n_elite]

        # Filter out invalid offspring (fitness == -999)
        valid_offspring = [o for o in offspring if o.fitness > -999]

        # New population = elites + best offspring to fill remaining
        self.population = elites + valid_offspring
        # Trim to pop_size (keep best)
        self.population = sorted(self.population, key=lambda x: x.fitness, reverse=True)[:self.pop_size]

        # Log
        self.logger.log_generation(self.get_stats())
        return self.generation < self.max_generations

    _tournament_select() → Individual:
        """Pick tournament_size random individuals, return the best."""
        candidates = random_sample(self.population, k=self.tournament_size)
        return max(candidates, key=lambda x: x.fitness or -9999)
```

---

## algorithms/afpo.py — Age-Fitness Pareto Optimization

```
class AFPO(AlgorithmRunner):

    __init__(config, evaluator, logger):
        super().__init__(config, evaluator, logger)
        self.pop_size = config["pop_size"]                     # e.g. 50
        self.max_generations = config["n_generations"]          # e.g. 200
        self.n_offspring = config.get("n_offspring_per_gen", 5)
        self.n_random_inject = config.get("inject_random_per_gen", 1)

    initialize():
        for i in range(self.pop_size):
            genome = create_random_genome(self.config)
            self.population.append(Individual(genome, age=0))

        self.evaluator.evaluate_batch(self.population)
        self.logger.log_generation(self._get_afpo_stats())

    step() → bool:
        self.generation += 1

        # --- 1. Age everyone ---
        for ind in self.population:
            ind.age += 1

        # --- 2. Inject random newcomers (age=0) ---
        newcomers = []
        for _ in range(self.n_random_inject):
            genome = create_random_genome(self.config)
            newcomers.append(Individual(genome, age=0))

        # --- 3. Create offspring from existing population ---
        offspring = []
        for _ in range(self.n_offspring):
            parent = random_choice(self.population)
            child_genome = parent.genome.mutate()
            offspring.append(Individual(child_genome, age=0))

        # --- 4. Evaluate new individuals ---
        new_individuals = newcomers + offspring
        self.evaluator.evaluate_batch(new_individuals)

        # Add to population (only valid ones)
        for ind in new_individuals:
            if ind.fitness > -999:
                self.population.append(ind)

        # --- 5. Pareto cull ---
        self.population = self._pareto_filter(self.population)

        # --- 6. Hard cap if still over pop_size ---
        if len(self.population) > self.pop_size:
            # Remove the "most dominated" individuals
            # Simple approach: sort by fitness, remove worst until at pop_size
            # Better approach: iteratively remove most-dominated
            self.population = self._trim_to_size(self.population, self.pop_size)

        # Log
        self.logger.log_generation(self._get_afpo_stats())
        return self.generation < self.max_generations


    _dominates(a, b) → bool:
        """Does individual A dominate B on (fitness, -age)?
        A dominates B if: A is at least as good on BOTH objectives
        AND strictly better on at least one."""
        a_better_fitness = a.fitness >= b.fitness
        a_younger = a.age <= b.age
        a_strictly_better = (a.fitness > b.fitness) or (a.age < b.age)
        return a_better_fitness and a_younger and a_strictly_better

    _pareto_filter(population) → list[Individual]:
        """Remove dominated individuals."""
        non_dominated = []
        for ind in population:
            is_dominated = False
            for other in population:
                if other is ind: continue
                if self._dominates(other, ind):
                    is_dominated = True
                    break
            if not is_dominated:
                non_dominated.append(ind)
        return non_dominated

    _trim_to_size(population, max_size) → list[Individual]:
        """If still over budget after pareto filter, remove excess.
        Strategy: iteratively remove the individual that is
        'most dominated' (closest to being dominated / worst fitness)."""
        while len(population) > max_size:
            # Simple: remove the oldest individual with below-median fitness
            median_fit = median([p.fitness for p in population])
            old_and_bad = [p for p in population if p.fitness < median_fit]
            if old_and_bad:
                worst = max(old_and_bad, key=lambda p: p.age)  # oldest of the bad
                population.remove(worst)
            else:
                # everyone is above median — just remove oldest
                oldest = max(population, key=lambda p: p.age)
                population.remove(oldest)
        return population

    _get_afpo_stats() → dict:
        stats = self.get_stats()    # base stats (best, avg, worst, pop_size)
        ages = [ind.age for ind in self.population]
        stats["age_max"] = max(ages)
        stats["age_avg"] = mean(ages)
        stats["age_distribution"] = histogram(ages, bins=10)
        stats["pareto_front_size"] = len(self._pareto_filter(self.population))
        return stats
```

---

## algorithms/pipeline.py — Chaining Algorithms

```
class Pipeline(AlgorithmRunner):
    """Runs multiple algorithms in sequence, passing populations between phases."""

    __init__(config, evaluator, logger):
        super().__init__(config, evaluator, logger)
        self.phases = config["pipeline"]     # list of {algorithm, params}
        self.current_phase_idx = 0
        self.current_runner = None
        self.total_generations = 0           # across all phases

    initialize():
        self._start_phase(0)

    step() → bool:
        if self.current_runner is None:
            return False

        # Run one step of current phase
        phase_continuing = self.current_runner.step()
        self.total_generations += 1

        if not phase_continuing:
            # Current phase finished — move to next
            self.current_phase_idx += 1
            if self.current_phase_idx >= len(self.phases):
                return False                 # all phases done

            # Hand off population to next phase
            outgoing_pop = self.current_runner.get_population()
            self._start_phase(self.current_phase_idx)
            self.current_runner.seed_population(outgoing_pop)

            # Log phase transition
            self.logger.log_event({
                "type": "phase_change",
                "phase": self.current_phase_idx,
                "algorithm": self.phases[self.current_phase_idx]["algorithm"],
            })

        return True

    _start_phase(phase_idx):
        phase = self.phases[phase_idx]
        algorithm_name = phase["algorithm"]
        params = phase["params"]

        # Factory: create the right runner
        if algorithm_name == "phc":
            self.current_runner = ParallelHillClimber(params, self.evaluator, self.logger)
        elif algorithm_name == "ga":
            self.current_runner = GeneticAlgorithm(params, self.evaluator, self.logger)
        elif algorithm_name == "afpo":
            self.current_runner = AFPO(params, self.evaluator, self.logger)

        self.current_runner.initialize()

    # Delegate getters to current runner
    get_best() → Individual:
        return self.current_runner.get_best() if self.current_runner else None

    get_population() → list[Individual]:
        return self.current_runner.get_population() if self.current_runner else []

    get_stats() → dict:
        stats = self.current_runner.get_stats() if self.current_runner else {}
        stats["phase"] = self.current_phase_idx
        stats["algorithm"] = self.phases[self.current_phase_idx]["algorithm"]
        stats["total_generations"] = self.total_generations
        return stats
```

---

## logger.py — Experiment Logger

```
class ExperimentLogger:

    __init__(experiment_id, output_dir="experiments"):
        self.experiment_id = experiment_id
        self.dir = f"{output_dir}/{experiment_id}"
        create_directory(self.dir)
        create_directory(f"{self.dir}/best_robots")
        self.log_file = open(f"{self.dir}/log.jsonl", "a")
        self.best_fitness_seen = -float("inf")
        self.websocket_callbacks = []        # for live streaming to frontend

    save_config(config):
        """Freeze the config for this experiment."""
        write_yaml(config, f"{self.dir}/config.yaml")

    log_generation(stats):
        """Append one generation of stats."""
        stats["timestamp"] = now_iso()
        stats["experiment_id"] = self.experiment_id
        self.log_file.write(json_dumps(stats) + "\n")
        self.log_file.flush()

        # Notify websocket listeners
        for callback in self.websocket_callbacks:
            callback({"type": "generation", "data": stats})

        # Save best robot if improved
        if stats.get("best_fitness", -999) > self.best_fitness_seen:
            self.best_fitness_seen = stats["best_fitness"]
            # actual saving happens via save_robot()

    log_event(event):
        """Log a non-generation event (phase change, etc)."""
        event["timestamp"] = now_iso()
        self.log_file.write(json_dumps(event) + "\n")
        self.log_file.flush()
        for callback in self.websocket_callbacks:
            callback(event)

    save_robot(individual, label="best"):
        """Save a robot's genome + morphology + fitness."""
        data = individual.to_dict()
        if individual.robot is not None:
            data["masses"] = individual.robot["masses"].tolist()
            data["springs"] = individual.robot["springs"].tolist()
            if "mask" in individual.robot:
                data["mask"] = individual.robot["mask"].tolist()
        np.save(f"{self.dir}/best_robots/{label}.npy", data)

    load_fitness_history() → list[dict]:
        """Read back the log for the API."""
        lines = read_lines(f"{self.dir}/log.jsonl")
        return [json_loads(line) for line in lines if line.strip()]

    register_websocket(callback):
        """Register a function to call on each log event (for live streaming)."""
        self.websocket_callbacks.append(callback)

    close():
        self.log_file.close()
```

---

## run_experiment.py — Entry Point

```
main():
    # Parse args
    config_path = parse_args()    # e.g. "configs/phc_then_afpo.yaml"

    # Load config
    config = load_yaml(config_path)
    set_random_seed(config["seed"])

    # Create experiment
    experiment_id = f"{config_name}_{timestamp}"
    logger = ExperimentLogger(experiment_id)
    logger.save_config(config)

    # Create evaluator
    evaluator = Evaluator(config["evaluation"], config.get("taichi", {}))

    # Create algorithm runner
    pipeline = config.get("pipeline", None)
    if pipeline:
        runner = Pipeline(config, evaluator, logger)
    else:
        # Single algorithm mode (determine from config)
        runner = create_runner_from_config(config, evaluator, logger)

    # Run
    print(f"Starting experiment: {experiment_id}")
    runner.initialize()

    while runner.step():
        stats = runner.get_stats()
        gen = stats["generation"]
        best = stats["best_fitness"]
        avg = stats["avg_fitness"]
        print(f"  Gen {gen:4d} | Best: {best:8.4f} | Avg: {avg:8.4f}")

        # Save best robot periodically
        if gen % 50 == 0:
            logger.save_robot(runner.get_best(), label=f"gen_{gen}")

    # Save final results
    logger.save_robot(runner.get_best(), label="final_best")

    summary = {
        "experiment_id": experiment_id,
        "algorithm": config.get("pipeline", [{}])[0].get("algorithm", "unknown"),
        "total_generations": runner.get_stats()["generation"],
        "best_fitness": runner.get_best().fitness,
        "total_evaluations": evaluator.eval_count,
    }
    write_json(summary, f"{logger.dir}/final_results.json")
    print(f"Done! Best fitness: {summary['best_fitness']:.4f}")
    print(f"Results saved to: {logger.dir}")

    logger.close()
```

---

## Week 2 Sanity Checks

```
# Run each independently and verify fitness improves

# Test 1: Hill Climber — should see steady improvement
python run_experiment.py --config configs/phc_only.yaml
# EXPECT: fitness increases over iterations, not flat

# Test 2: GA — should see faster improvement than PHC eventually
python run_experiment.py --config configs/ga_basic.yaml
# EXPECT: fitness curve — possibly slower start, but higher ceiling

# Test 3: AFPO — should see diverse age distribution
python run_experiment.py --config configs/afpo_basic.yaml
# EXPECT: ages range from 0 to ~50+, not all converging

# Test 4: Pipeline — PHC should give AFPO a head start
python run_experiment.py --config configs/phc_then_afpo.yaml
# EXPECT: fitness starts higher than cold-start AFPO

# Test 5: Check experiment folders
ls experiments/
# EXPECT: one folder per run, each with config.yaml, log.jsonl, best_robots/
```
# Week 3: The API Bridge + Frontend Scaffold

---

## api.py — FastAPI Server

```
# --- Setup ---

app = FastAPI()
EXPERIMENTS_DIR = "experiments"
active_experiments = {}          # experiment_id → background task handle


# --- REST Endpoints ---

GET /api/experiments
    """List all experiments (active + completed)."""
    results = []
    for folder in list_dirs(EXPERIMENTS_DIR):
        config = load_yaml(f"{EXPERIMENTS_DIR}/{folder}/config.yaml")
        summary_path = f"{EXPERIMENTS_DIR}/{folder}/final_results.json"

        entry = {
            "id": folder,
            "config_name": config.get("name", folder),
            "status": "completed" if file_exists(summary_path) else "running",
        }

        # Try to read latest stats from log
        log_path = f"{EXPERIMENTS_DIR}/{folder}/log.jsonl"
        if file_exists(log_path):
            last_line = read_last_line(log_path)
            if last_line:
                entry["latest_generation"] = last_line["generation"]
                entry["best_fitness"] = last_line.get("best_fitness")

        # If completed, include final summary
        if file_exists(summary_path):
            summary = load_json(summary_path)
            entry["best_fitness"] = summary["best_fitness"]
            entry["total_generations"] = summary["total_generations"]
            entry["total_evaluations"] = summary["total_evaluations"]

        # Read algorithm info from pipeline config
        pipeline = config.get("pipeline", [])
        entry["algorithms"] = [p["algorithm"] for p in pipeline]

        results.append(entry)

    return sorted(results, by=most_recent_first)


POST /api/experiments
    """Start a new experiment."""
    body: { config_name: str }    # or inline config dict

    config = load_yaml(f"configs/{body.config_name}")
    experiment_id = f"{body.config_name}_{timestamp}"

    # Launch in background (FastAPI BackgroundTasks or asyncio)
    task = background_run_experiment(config, experiment_id)
    active_experiments[experiment_id] = task

    return { "id": experiment_id, "status": "started" }


GET /api/experiments/{id}
    """Get full experiment metadata."""
    config = load_yaml(f"{EXPERIMENTS_DIR}/{id}/config.yaml")
    summary_path = f"{EXPERIMENTS_DIR}/{id}/final_results.json"
    status = "completed" if file_exists(summary_path) else "running"

    return {
        "id": id,
        "status": status,
        "config": config,
        "summary": load_json(summary_path) if status == "completed" else None,
    }


GET /api/experiments/{id}/fitness
    """Get fitness history for charting."""
    log = load_jsonl(f"{EXPERIMENTS_DIR}/{id}/log.jsonl")

    # Filter to generation-type entries only
    generations = [entry for entry in log if "generation" in entry]

    return {
        "generations": [
            {
                "generation": g["generation"],
                "best_fitness": g.get("best_fitness"),
                "avg_fitness": g.get("avg_fitness"),
                "worst_fitness": g.get("worst_fitness"),
                "pop_size": g.get("pop_size"),
                # AFPO-specific
                "age_max": g.get("age_max"),
                "age_avg": g.get("age_avg"),
                "pareto_front_size": g.get("pareto_front_size"),
                # Pipeline-specific
                "phase": g.get("phase"),
                "algorithm": g.get("algorithm"),
            }
            for g in generations
        ],
        # Phase transitions for pipeline runs
        "phase_changes": [
            entry for entry in log if entry.get("type") == "phase_change"
        ],
    }


GET /api/experiments/{id}/robots
    """List saved robot snapshots."""
    robot_dir = f"{EXPERIMENTS_DIR}/{id}/best_robots"
    robots = []
    for file in list_files(robot_dir, "*.npy"):
        data = np.load(file, allow_pickle=True).item()
        robots.append({
            "label": file.stem,              # "gen_50", "gen_100", "final_best"
            "fitness": data.get("fitness"),
            "n_masses": data.get("n_masses"),
            "n_springs": data.get("n_springs"),
        })
    return robots


GET /api/experiments/{id}/robots/{label}
    """Get full robot data for rendering."""
    data = np.load(f"{EXPERIMENTS_DIR}/{id}/best_robots/{label}.npy",
                   allow_pickle=True).item()
    return {
        "label": label,
        "fitness": data.get("fitness"),
        "n_masses": data["n_masses"],
        "n_springs": data["n_springs"],
        "masses": data["masses"],            # [[x,y], ...] list
        "springs": data["springs"],          # [[idx_a, idx_b], ...] list
        "mask": data.get("mask"),            # 8×8 grid if available
    }


GET /api/experiments/{id}/robots/{label}/replay
    """Get full simulation trajectory for animation."""
    # Load the robot
    data = np.load(f"{EXPERIMENTS_DIR}/{id}/best_robots/{label}.npy",
                   allow_pickle=True).item()

    # Rebuild robot and re-run simulation to capture trajectory
    robot = robot_from_dict(data)
    evaluator = create_evaluator_from_experiment_config(id)
    trajectory = evaluator.evaluate_with_trajectory(robot)

    return {
        "positions": trajectory["positions"].tolist(),
            # shape: [n_steps+1][n_masses][2]
        "activations": trajectory["activations"].tolist(),
            # shape: [n_steps][n_springs]
        "springs": data["springs"],
        "fitness": trajectory["fitness"],
        "n_steps": len(trajectory["positions"]),
        "dt": data.get("dt", 0.003),
    }


# --- WebSocket for Live Updates ---

WEBSOCKET /ws/experiments/{id}/live
    """Stream generation events in real-time."""

    async handle_connection(websocket, experiment_id):
        # Check if experiment is running
        if experiment_id not in active_experiments:
            send(websocket, {"type": "error", "message": "not running"})
            close(websocket)
            return

        # Register this websocket to receive logger events
        queue = async_queue()

        def on_event(event):
            queue.put(event)

        logger = get_logger_for_experiment(experiment_id)
        logger.register_websocket(on_event)

        # Also send backlog (all past generations)
        history = logger.load_fitness_history()
        send(websocket, {"type": "backlog", "data": history})

        # Stream new events as they arrive
        try:
            while True:
                event = await queue.get(timeout=30)
                send(websocket, event)
                if event.get("type") == "complete":
                    break
        except disconnect:
            pass
        finally:
            logger.unregister_websocket(on_event)


# --- Background Experiment Runner ---

async background_run_experiment(config, experiment_id):
    """Run experiment in background, logging results."""
    logger = ExperimentLogger(experiment_id)
    logger.save_config(config)
    evaluator = Evaluator(config["evaluation"], config.get("taichi", {}))

    # Create runner (same logic as run_experiment.py)
    runner = create_runner_from_config(config, evaluator, logger)
    runner.initialize()

    while runner.step():
        # Yield control to event loop so websocket can send
        await asyncio.sleep(0)

    # Save final
    logger.save_robot(runner.get_best(), label="final_best")
    write_json(runner_summary, f"{logger.dir}/final_results.json")

    # Notify websocket listeners
    for cb in logger.websocket_callbacks:
        cb({"type": "complete", "data": runner_summary})

    logger.close()
    del active_experiments[experiment_id]


# --- CORS (allow frontend on different port) ---

app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"])


# --- Startup ---

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

---

## Frontend Structure

```
frontend/src/
├── App.jsx                    ← router setup
├── api/
│   └── client.js              ← fetch wrappers for all API endpoints
├── hooks/
│   ├── useExperiments.js      ← fetch + poll experiment list
│   ├── useExperiment.js       ← fetch single experiment details + fitness
│   └── useWebSocket.js        ← connect to live experiment stream
├── pages/
│   ├── Dashboard.jsx          ← experiment list + start new
│   ├── ExperimentView.jsx     ← single experiment deep dive
│   └── CompareView.jsx        ← multi-experiment comparison
├── components/
│   ├── ExperimentCard.jsx     ← one card in the dashboard list
│   ├── FitnessChart.jsx       ← Recharts line chart
│   ├── PopulationPanel.jsx    ← AFPO scatter / GA histogram
│   ├── RobotViewer.jsx        ← canvas mass-spring animation
│   ├── VoxelGrid.jsx          ← 8×8 colored grid
│   ├── PhaseMarkers.jsx       ← vertical lines on charts for pipelines
│   └── LiveBadge.jsx          ← pulsing "LIVE" indicator
└── utils/
    └── colors.js              ← consistent color palette for algorithms
```

---

## frontend/src/api/client.js

```
BASE_URL = "http://localhost:8000"

async getExperiments():
    response = await fetch(BASE_URL + "/api/experiments")
    return response.json()

async getExperiment(id):
    response = await fetch(BASE_URL + "/api/experiments/" + id)
    return response.json()

async getFitnessHistory(id):
    response = await fetch(BASE_URL + "/api/experiments/" + id + "/fitness")
    return response.json()

async getRobots(id):
    response = await fetch(BASE_URL + "/api/experiments/" + id + "/robots")
    return response.json()

async getRobot(id, label):
    response = await fetch(BASE_URL + "/api/experiments/" + id + "/robots/" + label)
    return response.json()

async getReplay(id, label):
    response = await fetch(BASE_URL + "/api/experiments/" + id + "/robots/" + label + "/replay")
    return response.json()

async startExperiment(configName):
    response = await fetch(BASE_URL + "/api/experiments", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ config_name: configName })
    })
    return response.json()

connectWebSocket(experimentId, onMessage):
    ws = new WebSocket("ws://localhost:8000/ws/experiments/" + experimentId + "/live")
    ws.onmessage = (event) => onMessage(JSON.parse(event.data))
    ws.onerror = (error) => console.error("WS error:", error)
    return ws    // caller is responsible for ws.close()
```

---

## frontend/src/hooks/useExperiments.js

```
useExperiments():
    [experiments, setExperiments] = useState([])
    [loading, setLoading] = useState(true)

    useEffect:
        fetchExperiments()
        // Poll every 5 seconds for status updates
        interval = setInterval(fetchExperiments, 5000)
        return () => clearInterval(interval)

    async fetchExperiments():
        data = await client.getExperiments()
        setExperiments(data)
        setLoading(false)

    return { experiments, loading }
```

---

## frontend/src/hooks/useExperiment.js

```
useExperiment(experimentId):
    [experiment, setExperiment] = useState(null)
    [fitness, setFitness] = useState(null)
    [loading, setLoading] = useState(true)

    useEffect (on experimentId change):
        load experiment metadata
        load fitness history
        setLoading(false)

    return { experiment, fitness, loading }
```

---

## frontend/src/hooks/useWebSocket.js

```
useWebSocket(experimentId, enabled=true):
    [liveData, setLiveData] = useState([])
    [connected, setConnected] = useState(false)

    useEffect (on experimentId change):
        if not enabled: return

        ws = client.connectWebSocket(experimentId, (message) => {
            if message.type == "backlog":
                setLiveData(message.data)
            elif message.type == "generation":
                setLiveData(prev => [...prev, message.data])
            elif message.type == "complete":
                setConnected(false)
        })

        setConnected(true)
        return () => ws.close()

    return { liveData, connected }
```

---

## frontend/src/pages/Dashboard.jsx

```
Dashboard():
    { experiments, loading } = useExperiments()
    [selectedConfig, setSelectedConfig] = useState(null)

    return:
        <PageHeader title="EvoSim Dashboard" />

        // --- Start New Experiment ---
        <section>
            <h2>Start New Experiment</h2>
            <ConfigSelector
                options=["phc_only", "ga_basic", "afpo_basic", "phc_then_ga", "phc_then_afpo"]
                onSelect={setSelectedConfig}
            />
            <button onClick={() => client.startExperiment(selectedConfig)}>
                Launch
            </button>
        </section>

        // --- Experiment List ---
        <section>
            <h2>Experiments</h2>
            // Running experiments first, then completed
            for exp in experiments:
                <ExperimentCard
                    experiment={exp}
                    onClick={() => navigate("/experiment/" + exp.id)}
                />
        </section>

        // --- Quick Compare Button ---
        <button onClick={() => navigate("/compare")}>
            Compare Experiments
        </button>
```

---

## frontend/src/components/ExperimentCard.jsx

```
ExperimentCard({ experiment }):
    return:
        <div className="card">
            <div className="card-header">
                <span className="algo-tag">{experiment.algorithms.join(" → ")}</span>
                if experiment.status == "running":
                    <LiveBadge />
            </div>
            <div className="card-body">
                <p>ID: {experiment.id}</p>
                <p>Best Fitness: {experiment.best_fitness?.toFixed(4) || "—"}</p>
                <p>Generations: {experiment.latest_generation || experiment.total_generations}</p>
            </div>
        </div>
```

---

## frontend/src/components/FitnessChart.jsx

```
FitnessChart({ fitnessData, phaseChanges=[], height=400 }):
    // fitnessData: [{ generation, best_fitness, avg_fitness, worst_fitness }, ...]
    // phaseChanges: [{ generation, algorithm }, ...]

    return:
        <ResponsiveContainer height={height}>
            <LineChart data={fitnessData}>
                <XAxis dataKey="generation" />
                <YAxis />
                <Tooltip />
                <Legend />

                <Line dataKey="best_fitness"  stroke="#2563eb" strokeWidth={2} dot={false} />
                <Line dataKey="avg_fitness"   stroke="#7c3aed" strokeWidth={1} dot={false} />
                <Line dataKey="worst_fitness" stroke="#dc2626" strokeWidth={1} dot={false}
                      strokeDasharray="5 5" />

                // Phase transition markers
                for phase in phaseChanges:
                    <ReferenceLine x={phase.generation} stroke="#888" strokeDasharray="3 3"
                                   label={phase.algorithm} />
            </LineChart>
        </ResponsiveContainer>
```

---

## frontend/src/pages/ExperimentView.jsx — Week 3 skeleton only

```
ExperimentView():
    { id } = useParams()
    { experiment, fitness, loading } = useExperiment(id)

    // Live mode if experiment is running
    isLive = experiment?.status == "running"
    { liveData, connected } = useWebSocket(id, enabled=isLive)

    // Merge historical + live data
    chartData = isLive ? liveData : fitness?.generations

    if loading: return <Spinner />

    return:
        <PageHeader title={experiment.id}>
            if connected: <LiveBadge />
        </PageHeader>

        // --- Config Summary Sidebar ---
        <aside>
            <p>Algorithm: {experiment.config.pipeline.map(p => p.algorithm).join(" → ")}</p>
            <p>Status: {experiment.status}</p>
            <p>Best Fitness: {experiment.summary?.best_fitness}</p>
        </aside>

        // --- Fitness Chart ---
        <FitnessChart
            fitnessData={chartData}
            phaseChanges={fitness?.phase_changes}
        />

        // --- Placeholders for Week 4 ---
        <div>Population Panel — coming Week 4</div>
        <div>Robot Viewer — coming Week 4</div>
```

---

## Week 3 Sanity Checks

```
# 1. Start the API
cd backend
uvicorn api:app --reload --port 8000

# 2. Test with curl
curl http://localhost:8000/api/experiments
# EXPECT: JSON list of experiment folders from Week 2

curl http://localhost:8000/api/experiments/{some_id}/fitness
# EXPECT: JSON with generations array, fitness values

curl http://localhost:8000/api/experiments/{some_id}/robots
# EXPECT: JSON list of saved robot snapshots

# 3. Start the frontend
cd frontend
npm start
# Opens browser at localhost:3000

# 4. Verify:
# - Dashboard shows list of experiments from Week 2
# - Clicking an experiment shows fitness chart with real data
# - Can start a new experiment via the UI
# - New experiment appears in list with "running" status
```
# Week 4: The Frontend

---

## components/RobotViewer.jsx — Canvas Mass-Spring Animation

```
RobotViewer({ experimentId, robotLabel }):
    [replayData, setReplayData] = useState(null)
    [frame, setFrame] = useState(0)
    [playing, setPlaying] = useState(true)
    [speed, setSpeed] = useState(1.0)
    canvasRef = useRef()

    // --- Load replay data ---
    useEffect (on experimentId, robotLabel change):
        data = await client.getReplay(experimentId, robotLabel)
        setReplayData(data)
        setFrame(0)

    // --- Animation loop ---
    useEffect (on playing, speed, replayData):
        if not playing or not replayData: return

        interval = setInterval(() => {
            setFrame(prev => {
                next = prev + 1
                if next >= replayData.n_steps: return 0  // loop
                return next
            })
        }, (1000 / 60) / speed)    // 60fps adjusted by speed

        return () => clearInterval(interval)

    // --- Draw frame ---
    useEffect (on frame, replayData):
        if not replayData: return
        ctx = canvasRef.current.getContext("2d")
        drawFrame(ctx, replayData, frame)

    return:
        <div className="robot-viewer">
            <canvas ref={canvasRef} width={600} height={400} />

            // Controls
            <div className="controls">
                <button onClick={() => setPlaying(!playing)}>
                    {playing ? "⏸ Pause" : "▶ Play"}
                </button>
                <input type="range" min={0} max={replayData?.n_steps || 100}
                       value={frame} onChange={e => setFrame(e.target.value)} />
                <label>Speed:
                    <select value={speed} onChange={e => setSpeed(e.target.value)}>
                        <option value={0.25}>0.25×</option>
                        <option value={0.5}>0.5×</option>
                        <option value={1}>1×</option>
                        <option value={2}>2×</option>
                        <option value={4}>4×</option>
                    </select>
                </label>
                <span>Frame: {frame} / {replayData?.n_steps}</span>
            </div>
        </div>


drawFrame(ctx, replayData, frame):
    positions = replayData.positions[frame]    // [[x,y], ...] for each mass
    springs = replayData.springs               // [[idx_a, idx_b], ...]
    activations = frame < replayData.activations.length
                  ? replayData.activations[frame]
                  : null

    // --- Coordinate transform ---
    // Simulation space: x is horizontal, y is vertical (0 = ground)
    // Canvas space: y is inverted, need to scale + offset
    SCALE = 600         // pixels per simulation unit (tune this)
    OFFSET_X = 300      // center horizontally
    OFFSET_Y = 350      // ground near bottom

    toCanvas(simX, simY):
        return [simX * SCALE + OFFSET_X, OFFSET_Y - simY * SCALE]

    // --- Clear ---
    ctx.clearRect(0, 0, 600, 400)

    // --- Draw ground ---
    ctx.strokeStyle = "#888"
    ctx.lineWidth = 2
    groundY = OFFSET_Y    // y=0 in sim space
    ctx.beginPath()
    ctx.moveTo(0, groundY)
    ctx.lineTo(600, groundY)
    ctx.stroke()

    // --- Draw springs ---
    for i, [a, b] in enumerate(springs):
        [ax, ay] = toCanvas(positions[a][0], positions[a][1])
        [bx, by] = toCanvas(positions[b][0], positions[b][1])

        // Color by activation
        if activations:
            act = activations[i]
            if act > 0:
                // extending — red
                ctx.strokeStyle = `rgba(220, 38, 38, ${Math.abs(act)})`
            else:
                // compressing — blue
                ctx.strokeStyle = `rgba(37, 99, 235, ${Math.abs(act)})`
        else:
            ctx.strokeStyle = "#666"

        ctx.lineWidth = 2
        ctx.beginPath()
        ctx.moveTo(ax, ay)
        ctx.lineTo(bx, by)
        ctx.stroke()

    // --- Draw masses ---
    for [mx, my] in positions:
        [cx, cy] = toCanvas(mx, my)
        ctx.fillStyle = "#1f2937"
        ctx.beginPath()
        ctx.arc(cx, cy, 4, 0, 2 * Math.PI)
        ctx.fill()

    // --- Draw center of mass ---
    com_x = mean(positions.map(p => p[0]))
    com_y = mean(positions.map(p => p[1]))
    [comCx, comCy] = toCanvas(com_x, com_y)
    ctx.fillStyle = "#f59e0b"
    ctx.beginPath()
    ctx.arc(comCx, comCy, 6, 0, 2 * Math.PI)
    ctx.fill()
```

---

## components/VoxelGrid.jsx — 8×8 Morphology Display

```
VoxelGrid({ mask, size=160 }):
    // mask: 8×8 array of 0/1

    if not mask: return null

    cellSize = size / 8

    return:
        <svg width={size} height={size}>
            for row in range(8):
                for col in range(8):
                    filled = mask[row][col] == 1
                    <rect
                        x={col * cellSize}
                        y={row * cellSize}
                        width={cellSize}
                        height={cellSize}
                        fill={filled ? "#3b82f6" : "#f1f5f9"}
                        stroke="#cbd5e1"
                        strokeWidth={1}
                    />
        </svg>
```

---

## components/PopulationPanel.jsx

```
PopulationPanel({ fitnessData, algorithm }):
    // Shows different visualizations based on algorithm type

    latestGen = fitnessData[fitnessData.length - 1]

    if algorithm includes "afpo":
        return <AFPOScatter data={latestGen} />
    else:
        return <FitnessHistogram data={latestGen} />


AFPOScatter({ data }):
    // Scatterplot: X = age, Y = fitness
    // Each dot is an individual
    // Pareto front drawn as a connected line

    // NOTE: this requires the API to return per-individual data
    // for the current generation. If not available, use the
    // aggregate stats (age_avg, age_max, pareto_front_size)
    // and show a simpler summary instead

    return:
        <ResponsiveContainer height={300}>
            <ScatterChart>
                <XAxis dataKey="age" name="Age" />
                <YAxis dataKey="fitness" name="Fitness" />
                <Tooltip />
                <Scatter data={data.individuals} fill="#7c3aed" />
                // Pareto front as a line
                <Line data={data.pareto_front} stroke="#f59e0b" strokeWidth={2} />
            </ScatterChart>
        </ResponsiveContainer>

    // FALLBACK if per-individual data not available:
    return:
        <div className="afpo-summary">
            <Stat label="Pop Size" value={data.pop_size} />
            <Stat label="Pareto Front" value={data.pareto_front_size} />
            <Stat label="Avg Age" value={data.age_avg?.toFixed(1)} />
            <Stat label="Max Age" value={data.age_max} />
        </div>


FitnessHistogram({ data }):
    // Simple bar chart of fitness distribution
    // Bins: split fitness range into 10 buckets, count individuals per bucket

    return:
        <ResponsiveContainer height={300}>
            <BarChart data={histogram_bins}>
                <XAxis dataKey="range" />
                <YAxis />
                <Bar dataKey="count" fill="#2563eb" />
            </BarChart>
        </ResponsiveContainer>
```

---

## pages/ExperimentView.jsx — Full Version

```
ExperimentView():
    { id } = useParams()
    { experiment, fitness, loading } = useExperiment(id)
    [robots, setRobots] = useState([])
    [selectedRobot, setSelectedRobot] = useState(null)
    [robotData, setRobotData] = useState(null)

    // Live mode
    isLive = experiment?.status == "running"
    { liveData, connected } = useWebSocket(id, enabled=isLive)
    chartData = isLive ? liveData : fitness?.generations

    // Load robot list
    useEffect:
        robots = await client.getRobots(id)
        setRobots(robots)
        if robots.length > 0:
            // Auto-select the best robot
            best = robots.find(r => r.label == "final_best") || robots[0]
            setSelectedRobot(best.label)

    // Load robot detail when selected
    useEffect (on selectedRobot):
        if selectedRobot:
            data = await client.getRobot(id, selectedRobot)
            setRobotData(data)

    // Determine algorithm type for panel switching
    algorithms = experiment?.config?.pipeline?.map(p => p.algorithm) || []
    currentAlgo = algorithms[algorithms.length - 1] || "unknown"

    if loading: return <Spinner />

    return:
        <div className="experiment-view">

            // --- Header ---
            <header>
                <h1>{experiment.id}</h1>
                <span className="algo-tags">
                    {algorithms.map(a => <AlgoTag key={a} name={a} />)}
                </span>
                if connected: <LiveBadge />
                <span>Status: {experiment.status}</span>
            </header>

            // --- Main Content: Two Column Layout ---
            <div className="main-grid">

                // LEFT COLUMN: Charts
                <div className="charts-column">
                    // Fitness over time
                    <section>
                        <h2>Fitness History</h2>
                        <FitnessChart
                            fitnessData={chartData}
                            phaseChanges={fitness?.phase_changes}
                        />
                    </section>

                    // Population stats
                    <section>
                        <h2>Population</h2>
                        <PopulationPanel
                            fitnessData={chartData}
                            algorithm={currentAlgo}
                        />
                    </section>
                </div>

                // RIGHT COLUMN: Robot Viewer
                <div className="robot-column">
                    // Robot selector dropdown
                    <section>
                        <h2>Best Robot</h2>
                        <select value={selectedRobot}
                                onChange={e => setSelectedRobot(e.target.value)}>
                            for robot in robots:
                                <option value={robot.label}>
                                    {robot.label} (fitness: {robot.fitness?.toFixed(4)})
                                </option>
                        </select>
                    </section>

                    // Animation
                    if selectedRobot:
                        <RobotViewer experimentId={id} robotLabel={selectedRobot} />

                    // Voxel grid
                    if robotData?.mask:
                        <section>
                            <h3>Morphology</h3>
                            <VoxelGrid mask={robotData.mask} />
                            <p>{robotData.n_masses} masses, {robotData.n_springs} springs</p>
                        </section>
                </div>
            </div>

            // --- Config Details (collapsible) ---
            <details>
                <summary>Experiment Config</summary>
                <pre>{JSON.stringify(experiment.config, null, 2)}</pre>
            </details>
        </div>
```

---

## pages/CompareView.jsx

```
CompareView():
    { experiments } = useExperiments()
    [selected, setSelected] = useState([])     // list of experiment IDs
    [fitnessData, setFitnessData] = useState({})  // id → fitness history
    [bestRobots, setBestRobots] = useState({})    // id → robot data

    // Algorithm color map
    COLORS = {
        "phc": "#2563eb",       // blue
        "ga": "#7c3aed",        // purple
        "afpo": "#059669",      // green
        "phc→ga": "#dc2626",    // red
        "phc→afpo": "#f59e0b",  // amber
    }

    // Load fitness data when selection changes
    useEffect (on selected change):
        for id in selected:
            if id not in fitnessData:
                data = await client.getFitnessHistory(id)
                setFitnessData(prev => { ...prev, [id]: data })
                // Also load best robot
                robot = await client.getRobot(id, "final_best")
                setBestRobots(prev => { ...prev, [id]: robot })

    // Build overlaid chart data
    overlaidSeries = selected.map(id => ({
        id: id,
        algorithm: getAlgorithmLabel(fitnessData[id]),
        color: COLORS[getAlgorithmLabel(fitnessData[id])] || "#888",
        data: fitnessData[id]?.generations || [],
    }))

    return:
        <div className="compare-view">
            <h1>Compare Experiments</h1>

            // --- Experiment Selector ---
            <section>
                <h2>Select Experiments to Compare</h2>
                for exp in experiments:
                    <label>
                        <input type="checkbox"
                               checked={selected.includes(exp.id)}
                               onChange={() => toggle(exp.id, selected, setSelected)} />
                        {exp.id} — {exp.algorithms.join("→")}
                        (best: {exp.best_fitness?.toFixed(4)})
                    </label>
            </section>

            // --- Overlaid Fitness Chart ---
            <section>
                <h2>Fitness Comparison</h2>
                <OverlaidFitnessChart series={overlaidSeries} />
            </section>

            // --- Summary Table ---
            <section>
                <h2>Summary</h2>
                <table>
                    <thead>
                        <tr>
                            <th>Experiment</th>
                            <th>Algorithm</th>
                            <th>Best Fitness</th>
                            <th>Generations</th>
                            <th>Evaluations</th>
                        </tr>
                    </thead>
                    <tbody>
                        for id in selected:
                            exp = experiments.find(e => e.id == id)
                            <tr>
                                <td>{id}</td>
                                <td>{exp.algorithms.join(" → ")}</td>
                                <td>{exp.best_fitness?.toFixed(4)}</td>
                                <td>{exp.total_generations}</td>
                                <td>{exp.total_evaluations}</td>
                            </tr>
                    </tbody>
                </table>
            </section>

            // --- Side-by-Side Robots ---
            <section>
                <h2>Best Robots</h2>
                <div className="robot-grid">
                    for id in selected:
                        <div className="robot-card">
                            <h3>{getAlgorithmLabel(fitnessData[id])}</h3>
                            <RobotViewer experimentId={id} robotLabel="final_best" />
                            if bestRobots[id]?.mask:
                                <VoxelGrid mask={bestRobots[id].mask} size={100} />
                            <p>Fitness: {bestRobots[id]?.fitness?.toFixed(4)}</p>
                        </div>
                </div>
            </section>
        </div>


OverlaidFitnessChart({ series }):
    // Multiple line series on one chart, each a different color

    return:
        <ResponsiveContainer height={500}>
            <LineChart>
                <XAxis dataKey="generation" type="number"
                       domain={[0, "dataMax"]} />
                <YAxis />
                <Tooltip />
                <Legend />

                for s in series:
                    <Line
                        data={s.data}
                        dataKey="best_fitness"
                        name={s.algorithm + " (" + s.id.slice(-6) + ")"}
                        stroke={s.color}
                        strokeWidth={2}
                        dot={false}
                    />
            </LineChart>
        </ResponsiveContainer>
```

---

## App.jsx — Router

```
App():
    return:
        <Router>
            <NavBar />
            <Routes>
                <Route path="/" element={<Dashboard />} />
                <Route path="/experiment/:id" element={<ExperimentView />} />
                <Route path="/compare" element={<CompareView />} />
            </Routes>
        </Router>


NavBar():
    return:
        <nav>
            <Link to="/">🧬 EvoSim</Link>
            <Link to="/">Dashboard</Link>
            <Link to="/compare">Compare</Link>
        </nav>
```

---

## Week 4 Sanity Checks

```
# 1. Start backend
cd backend && uvicorn api:app --reload --port 8000

# 2. Start frontend
cd frontend && npm start

# 3. Verify Dashboard
# - Shows list of completed experiments from Week 2
# - Cards show algorithm names, fitness, status

# 4. Verify Experiment View
# - Click an experiment → fitness chart renders with real data
# - Robot selector shows available snapshots
# - Robot animation plays (masses move, springs colored by activation)
# - Voxel grid shows the 8×8 morphology

# 5. Verify Compare View
# - Select 2-3 experiments
# - Overlaid fitness chart shows multiple curves
# - Table compares best fitness, generations, evaluations
# - Side-by-side robots animate

# 6. Verify Live Mode
# - Start a new experiment from Dashboard
# - Click into it → should show LIVE badge
# - Fitness chart updates in real-time as generations complete

# 7. Screenshot everything for the presentation
```
# Week 5: Experiments, Analysis, Presentation

---

## Experiment Runs — run_all_experiments.py

```
"""Run the full experiment suite with multiple seeds for statistical rigor."""

CONFIGS = [
    "phc_only.yaml",
    "ga_basic.yaml",
    "afpo_basic.yaml",
    "phc_then_ga.yaml",
    "phc_then_afpo.yaml",
]

SEEDS = [42, 123, 456]    # 3 seeds per config = 15 total runs

main():
    for config_name in CONFIGS:
        for seed in SEEDS:
            config = load_yaml(f"configs/{config_name}")
            config["seed"] = seed

            experiment_id = f"{config_name.replace('.yaml','')}_{seed}"
            print(f"Running: {experiment_id}")

            logger = ExperimentLogger(experiment_id)
            logger.save_config(config)
            evaluator = Evaluator(config["evaluation"])

            runner = create_runner_from_config(config, evaluator, logger)
            runner.initialize()

            while runner.step():
                stats = runner.get_stats()
                if stats["generation"] % 25 == 0:
                    print(f"  Gen {stats['generation']} | Best: {stats['best_fitness']:.4f}")

            logger.save_robot(runner.get_best(), label="final_best")
            save_summary(logger.dir, runner, evaluator)
            logger.close()
            print(f"  Done — Best: {runner.get_best().fitness:.4f}")

    print("All experiments complete!")
```

---

## Analysis — analyze_results.py

```
"""Analyze experiment results and generate comparison data."""

main():
    # --- Load all experiments ---
    experiments = {}
    for folder in list_dirs("experiments"):
        summary = load_json(f"experiments/{folder}/final_results.json")
        fitness_log = load_jsonl(f"experiments/{folder}/log.jsonl")
        config = load_yaml(f"experiments/{folder}/config.yaml")

        algo_label = get_algorithm_label(config)    # "phc", "ga", "afpo", "phc→ga", "phc→afpo"
        seed = config["seed"]

        experiments[folder] = {
            "algo": algo_label,
            "seed": seed,
            "best_fitness": summary["best_fitness"],
            "total_evaluations": summary["total_evaluations"],
            "generations": fitness_log,
        }

    # --- Group by algorithm ---
    by_algo = group_by(experiments.values(), key=lambda x: x["algo"])
    # { "phc": [run1, run2, run3], "ga": [...], ... }

    # --- Table 1: Best fitness per algorithm (mean ± std across seeds) ---
    print("Algorithm Comparison:")
    print(f"{'Algorithm':<15} {'Best (mean ± std)':<25} {'Evals (mean)':<15}")
    for algo, runs in by_algo.items():
        fitnesses = [r["best_fitness"] for r in runs]
        evals = [r["total_evaluations"] for r in runs]
        print(f"{algo:<15} {mean(fitnesses):.4f} ± {std(fitnesses):.4f}"
              f"   {mean(evals):.0f}")

    # --- Analysis 1: Does PHC seeding help? ---
    print("\nPHC Seeding Effect:")
    ga_solo = [r["best_fitness"] for r in by_algo["ga"]]
    ga_seeded = [r["best_fitness"] for r in by_algo["phc→ga"]]
    print(f"  GA alone:     {mean(ga_solo):.4f} ± {std(ga_solo):.4f}")
    print(f"  PHC→GA:       {mean(ga_seeded):.4f} ± {std(ga_seeded):.4f}")
    print(f"  Improvement:  {mean(ga_seeded) - mean(ga_solo):.4f}")
    # Same for AFPO
    afpo_solo = [r["best_fitness"] for r in by_algo["afpo"]]
    afpo_seeded = [r["best_fitness"] for r in by_algo["phc→afpo"]]
    print(f"  AFPO alone:   {mean(afpo_solo):.4f} ± {std(afpo_solo):.4f}")
    print(f"  PHC→AFPO:     {mean(afpo_seeded):.4f} ± {std(afpo_seeded):.4f}")
    print(f"  Improvement:  {mean(afpo_seeded) - mean(afpo_solo):.4f}")

    # --- Analysis 2: Convergence speed ---
    # How many evaluations to reach 80% of the best-ever fitness?
    overall_best = max(r["best_fitness"] for r in experiments.values())
    threshold = 0.8 * overall_best

    print(f"\nConvergence to {threshold:.4f} (80% of best):")
    for algo, runs in by_algo.items():
        evals_to_threshold = []
        for run in runs:
            for gen in run["generations"]:
                if gen.get("best_fitness", 0) >= threshold:
                    evals_to_threshold.append(gen["generation"])
                    break
            else:
                evals_to_threshold.append(None)    # never reached
        reached = [e for e in evals_to_threshold if e is not None]
        if reached:
            print(f"  {algo:<15} {mean(reached):.0f} generations (reached {len(reached)}/{len(runs)})")
        else:
            print(f"  {algo:<15} never reached")

    # --- Analysis 3: Morphological diversity ---
    # How different are the final best robots across seeds?
    print("\nMorphological Diversity (best robot mass counts):")
    for algo, runs in by_algo.items():
        mass_counts = []
        for folder, data in experiments.items():
            if data["algo"] == algo:
                robot = load_npy(f"experiments/{folder}/best_robots/final_best.npy")
                mass_counts.append(robot["n_masses"])
        print(f"  {algo:<15} masses: {mass_counts} (std: {std(mass_counts):.1f})")

    # --- Export for frontend comparison view ---
    # (the API already serves this data, but having a static export is useful)
    write_json({
        "by_algorithm": {
            algo: {
                "best_fitness_mean": mean([r["best_fitness"] for r in runs]),
                "best_fitness_std": std([r["best_fitness"] for r in runs]),
                "runs": [r["best_fitness"] for r in runs],
            }
            for algo, runs in by_algo.items()
        }
    }, "experiments/analysis_summary.json")
```

---

## Competition — competition.py (STRETCH GOAL)

```
"""Head-to-head robot competition. Stretch goal — implement only if ahead of schedule."""

# --- Approach: Side-by-Side Visual Comparison ---
# (Not shared physics space — that's too complex for the timeline)
# Just replay best robots from different algorithms next to each other

class CompetitionRunner:

    __init__(experiment_ids: list[str]):
        self.robots = {}
        for exp_id in experiment_ids:
            robot_data = load_npy(f"experiments/{exp_id}/best_robots/final_best.npy")
            self.robots[exp_id] = robot_data

    run_round_robin() → list[dict]:
        """Compare all pairs of robots by fitness."""
        results = []
        pairs = all_pairs(self.robots.keys())

        for id_a, id_b in pairs:
            fitness_a = self.robots[id_a]["fitness"]
            fitness_b = self.robots[id_b]["fitness"]

            result = {
                "robot_a": id_a,
                "robot_b": id_b,
                "fitness_a": fitness_a,
                "fitness_b": fitness_b,
                "winner": id_a if fitness_a > fitness_b else id_b,
                "margin": abs(fitness_a - fitness_b),
            }
            results.append(result)

        return results

    generate_bracket(results) → dict:
        """Arrange results into a tournament bracket for display."""
        # Sort robots by win count
        wins = count_wins_per_robot(results)
        ranked = sorted(wins.items(), key=lambda x: x[1], reverse=True)
        return {
            "ranking": [{"id": id, "wins": w} for id, w in ranked],
            "matches": results,
        }


# --- API endpoint (add to api.py) ---

POST /api/compete
    body: { experiment_ids: [str] }
    runner = CompetitionRunner(body.experiment_ids)
    results = runner.run_round_robin()
    bracket = runner.generate_bracket(results)
    return bracket


# --- Frontend component (add to pages/) ---

CompetitionArena():
    [selectedIds, setSelectedIds] = useState([])
    [results, setResults] = useState(null)

    runCompetition():
        data = await client.post("/api/compete", { experiment_ids: selectedIds })
        setResults(data)

    return:
        <h1>Competition Arena</h1>

        // Experiment selector (checkboxes)
        <ExperimentSelector onSelect={setSelectedIds} />
        <button onClick={runCompetition}>Run Tournament</button>

        if results:
            // Ranking table
            <table>
                <tr><th>Rank</th><th>Experiment</th><th>Wins</th></tr>
                for i, entry in enumerate(results.ranking):
                    <tr>
                        <td>{i + 1}</td>
                        <td>{entry.id}</td>
                        <td>{entry.wins}</td>
                    </tr>
            </table>

            // Side-by-side replay of top 2
            <div className="arena-split">
                <RobotViewer experimentId={results.ranking[0].id} robotLabel="final_best" />
                <div className="vs">VS</div>
                <RobotViewer experimentId={results.ranking[1].id} robotLabel="final_best" />
            </div>
```

---

## Presentation Script

```
TOTAL TIME: ~8-10 minutes (adjust to your class format)

1. HOOK (30 sec)
   "What if you could evolve robots the same way nature does?"
   Show side-by-side: generation 1 robot (barely moves) vs final robot (locomotion)

2. PROBLEM SETUP (1 min)
   "This simulator uses gradient descent — one optimization method.
    I wanted to compare it against evolutionary approaches."
   Show: architecture diagram (backend/frontend split)
   Show: the three algorithms (PHC, GA, AFPO) in one sentence each

3. CPPN DEMO (1 min)
   "Instead of designing robots by hand, I used an indirect encoding."
   Show: CPPN concept (inputs → network → body shape)
   Show: VoxelGrid of 4-5 different CPPN-generated morphologies
   "The genome is a recipe, not a blueprint."

4. LIVE DEMO (2 min)
   Open Dashboard → show experiment list
   Click into a completed PHC→AFPO run
   Show: fitness curve with phase transition line
   Show: best robot animation
   "This body plan emerged entirely from evolution."

5. THE COMPARISON (2 min) — THIS IS THE KEY SLIDE
   Open Compare View
   Show: overlaid fitness curves (all 5 configs)
   Show: summary table
   Key findings:
   - "PHC seeding improved GA by X% and AFPO by Y%"
   - "AFPO found Z% better solutions than GA given the same compute budget"
   - "The best morphologies from AFPO were [describe] while GA converged to [describe]"

6. AFPO DEEP DIVE (1 min)
   Show: age-fitness scatter plot
   "AFPO protects young solutions from being culled before they develop.
    This creates a diverse population where old high-fitness individuals
    coexist with young explorers."

7. WRAP-UP (30 sec)
   "Three algorithms, same framework, same simulator, fair comparison.
    Evolution with age-based protection finds more diverse and often
    better morphologies than standard genetic algorithms."

BACKUP: If live demo breaks, have:
   - Screenshots of all pages
   - Pre-exported fitness curve PNGs (matplotlib from analyze_results.py)
   - GIF of best robot animation
```

---

## Final Deliverables Checklist

```
CODE:
[ ] backend/genome/cppn.py          — CPPN genome with mutation
[ ] backend/genome/direct.py        — fallback direct mask genome
[ ] backend/algorithms/base.py      — interface + Evaluator + Individual
[ ] backend/algorithms/hill_climber.py
[ ] backend/algorithms/genetic.py
[ ] backend/algorithms/afpo.py
[ ] backend/algorithms/pipeline.py
[ ] backend/logger.py               — experiment logging
[ ] backend/api.py                  — FastAPI server
[ ] backend/run_experiment.py       — CLI entry point
[ ] backend/simulation/robot.py     — modified with sample_robot_from_genome
[ ] backend/simulation/simulator.py — modified with evaluate_only
[ ] frontend/                       — React app with all pages/components
[ ] configs/                        — 5 preset configs

EXPERIMENTS:
[ ] 15 experiment runs (5 configs × 3 seeds)
[ ] experiments/analysis_summary.json
[ ] Screenshots of all frontend pages

DOCUMENTATION:
[ ] README.md with:
    - Architecture diagram
    - How to run (backend + frontend)
    - Algorithm descriptions
    - Results summary
    - What you'd do differently

PRESENTATION:
[ ] Slide deck or live demo script
[ ] Backup screenshots + GIFs
```