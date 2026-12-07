import numpy as np
from pathlib import Path

from src.evaluation.spoc_esa import create_problem
from src.optimization.solver_ga import run_ga
from src.utils.visualization import plot_convergence


LEVEL = "hard"  # beginner / intermediate / hard

GA_CONFIGS = {
    "beginner": {
        "pop_size": 50,
        "generations": 50,
        "crossover_prob": 0.9,
        "mutation_prob": 0.25,
        "mutation_sigma": 0.10,
        "tournament_size": 3,
        "elitism": 1,
        "search_scale": 0.4,
        "seed": 42
    },

    "intermediate": {
        "pop_size": 50,
        "generations": 100,
        "crossover_prob": 1.0,
        "mutation_prob": 0.25,
        "mutation_sigma": 0.05,
        "tournament_size": 5,
        "elitism": 1,
        "search_scale": 0.5,
        "seed": 42
    },

    "hard": {
        "pop_size": 50,
        "generations": 150,
        "crossover_prob": 0.8,
        "mutation_prob": 0.25,
        "mutation_sigma": 0.05,
        "tournament_size": 5,
        "elitism": 1,
        "search_scale": 0.4,
        "seed": 42
    }
}


def main():
    if LEVEL not in GA_CONFIGS:
        raise ValueError("Niveli duhet te jete beginner, intermediate ose hard.")

    print("=" * 50)
    print(f"GENETIC ALGORITHM - {LEVEL.upper()}")
    print("=" * 50)

    config = GA_CONFIGS[LEVEL]

    # Krijimi i evaluatorit
    udp = create_problem(LEVEL, verbose=False)

    print(f"Number of satellites: {udp.n_sat}")
    print(f"Population size: {config['pop_size']}")
    print(f"Generations: {config['generations']}")

    # Ekzekutimi i Genetic Algorithm
    best_solution, best_fitness, history = run_ga(
        udp,
        **config,
        problem_name=LEVEL.capitalize()
    )

    print("\nOptimization completed!")
    print(f"Best fitness: {best_fitness:.10f}")

    # Ruajtja e zgjidhjes me te mire
    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    solution_path = output_dir / f"best_solution_{LEVEL}.npy"
    np.save(solution_path, best_solution)

    print(f"Best solution saved to: {solution_path}")

    # Vizualizimi i konvergjences
    plot_convergence(history)

    print("\nVisualizing best solution...")
    udp.plot(best_solution, figsize=(27, 10))

    print("\nSimulating image reconstruction...")

    udp.plot_simulated_reconstruction(
        best_solution,
        M=100,
        grid_size=256,
        image_path="data/nebula.jpg"
    )


if __name__ == "__main__":
    main()
