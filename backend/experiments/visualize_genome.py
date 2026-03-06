"""
Visualize an evolved CPPN genome
Usage: python visualize_genome.py [path_to_genome.npy]
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from genome.cppn import CPPNGenome

def show_mask(mask):
    """ASCII visualization of robot morphology"""
    print('\nRobot Morphology (8x8 grid):')
    print('  ' + '-' * 17)
    for row in range(8):
        line = '  |'
        for col in range(8):
            line += ' #' if mask[7-row, col] else ' .'
        line += ' |'
        print(line)
    print('  ' + '-' * 17)
    print('  (# = filled voxel, . = empty)')

def main():
    # Default path or use command line argument
    if len(sys.argv) > 1:
        genome_path = sys.argv[1]
    else:
        # Try to find most recent results
        results_dir = os.path.join(os.path.dirname(__file__), 'results')
        if not os.path.exists(results_dir):
            results_dir = 'results'

        if os.path.exists(results_dir):
            runs = sorted([d for d in os.listdir(results_dir) if d.startswith('hill_climber')])
            if runs:
                genome_path = os.path.join(results_dir, runs[-1], 'best_genome.npy')
            else:
                print("No results found. Run an evolution first!")
                return
        else:
            print("No results directory found.")
            return

    print(f"Loading genome from: {genome_path}")

    # Load genome
    data = np.load(genome_path, allow_pickle=True).item()
    genome = CPPNGenome.from_dict(data)

    # Print genome info
    print(f"\n{'='*50}")
    print("GENOME STRUCTURE")
    print(f"{'='*50}")
    print(f"  Total Nodes: {len(genome.nodes)}")
    print(f"  - Input nodes: 4 (x, y, distance, bias)")
    print(f"  - Output node: 1")
    hidden = [n for n in genome.nodes if n.layer > 0]
    print(f"  - Hidden nodes: {len(hidden)}")

    enabled = sum(1 for c in genome.connections if c.enabled)
    print(f"\n  Total Connections: {len(genome.connections)}")
    print(f"  - Enabled: {enabled}")
    print(f"  - Disabled: {len(genome.connections) - enabled}")

    # Show hidden node activations
    if hidden:
        act_names = {
            0: 'identity', 1: 'sigmoid', 2: 'tanh', 3: 'sin',
            4: 'cos', 5: 'gaussian', 6: 'abs', 7: 'step'
        }
        print(f"\n  Hidden Node Activations:")
        for n in hidden:
            print(f"    Node {n.id}: {act_names[n.activation_fn]} (layer {n.layer})")

    # Generate and show mask
    print(f"\n{'='*50}")
    print("MORPHOLOGY")
    print(f"{'='*50}")

    mask = genome.to_mask()
    if mask is not None:
        print(f"  Filled cells: {mask.sum()}/64 ({100*mask.sum()/64:.1f}%)")
        show_mask(mask)
    else:
        print("  Empty morphology (no valid mask)")

    # Convert to robot stats
    from robot import genome_to_robot
    robot = genome_to_robot(genome)
    if robot:
        print(f"\n{'='*50}")
        print("ROBOT STRUCTURE")
        print(f"{'='*50}")
        print(f"  Masses: {robot['n_masses']}")
        print(f"  Springs: {robot['n_springs']}")

if __name__ == "__main__":
    main()
