from src.evaluation.spoc_esa import (create_problem, propagate_formation)
from src.optimization.solver_ga import (
    initialize_population,
    evaluate_population,
    get_best_individual,
    tournament_selection,
    arithmetic_crossover,
    gaussian_mutation,
    run_ga
)
from src.utils.visualization import plot_convergence
import numpy as np


print("TEST 1: Krijimi i evaluatorit")

LEVEL = "hard"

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
        "seed": 25
    }
}

config = GA_CONFIGS[LEVEL]
udp = create_problem(LEVEL, verbose=False)

lower, upper = udp.get_bounds()

print("TEST 2: Inicializimi i popullates")

population = initialize_population(
    np.maximum(lower, -0.1),
    np.minimum(upper, 0.1),
    pop_size=10,
    seed=42
)

print("Population shape:", population.shape)

dimension = len(udp.get_bounds()[0])
assert population.shape == (10, dimension)

print("\nTEST 3: Kontrollimi i sateliteve pas propagimit")

N = udp.n_sat

for name, individual in [
    ("Zero solution", np.zeros(6 * N)),
    ("Random solution", population[0])
]:
    dx0 = np.column_stack([
        individual[i * N:(i + 1) * N]
        for i in range(6)
    ])

    print(f"\n{name}:")

    for k, stm in enumerate(udp.stms):
        d_ic = dx0 * udp.scaling_factor
        points = propagate_formation(d_ic, stm) / udp.scaling_factor

        if k != 0:
            points = points / udp.inflation_factor

        valid = (
            (np.max(points, axis=1) < 1) &
            (np.min(points, axis=1) > -1)
        )

        print(f"Measurement {k + 1}: {np.sum(valid)}/{N} satellites")

print("TEST 4: Kontrollimi i kufijve")

assert (population >= lower).all()
assert (population <= upper).all()

print("TEST 5: Vleresimi i popullates")

fitness_values = evaluate_population(udp, population)

print("Minimum fitness:", np.min(fitness_values))
print("Maximum fitness:", np.max(fitness_values))
print("Unique fitness values:", np.unique(fitness_values))

print("Fitness values:", fitness_values)
assert len(fitness_values) == 10

print("TEST 6: Gjetja e individit me te mire")

best_individual, best_fitness = get_best_individual(
    population,
    fitness_values
)

print("Best fitness:", best_fitness)
assert best_individual.shape == (dimension,)


print("\nTEST 7: Tournament Selection")

rng = np.random.default_rng(42)

parent = tournament_selection(
    population,
    fitness_values,
    tournament_size=3,
    rng=rng
)

assert parent.shape == (dimension,)
assert any(np.array_equal(parent, ind) for ind in population)

print("Tournament Selection: OK")


print("\nTEST 8: Arithmetic Crossover")

parent1 = population[0]
parent2 = population[1]

child1, child2 = arithmetic_crossover(
    parent1,
    parent2,
    crossover_prob=1.0,
    rng=rng
)

assert child1.shape == (dimension,)
assert child2.shape == (dimension,)

assert np.allclose(child1 + child2, parent1 + parent2)

print("Crossover: OK")


print("\nTEST 9: Gaussian Mutation")

mutated = gaussian_mutation(
    child1,
    np.maximum(lower, -0.1),
    np.minimum(upper, 0.1),
    mutation_prob=1.0,
    mutation_sigma=0.05,
    rng=rng
)

assert mutated.shape == (dimension,)
assert np.all(mutated >= np.maximum(lower, -0.1))
assert np.all(mutated <= np.minimum(upper, 0.1))

print("Mutation: OK")


print("\nTEST 10: Run Genetic Algorithm")

generations=100
best_solution, best_fitness, history = run_ga(
    udp,
    **config,
    problem_name=LEVEL.capitalize()
)

print("Best fitness:", best_fitness)
print("Solution dimension:", len(best_solution))
print("History length:", len(history))

assert len(best_solution) == dimension
assert np.isfinite(best_fitness)
assert len(history) == generations + 1
assert all(
    history[i + 1] <= history[i]
    for i in range(len(history) - 1)
)
print("Run GA: OK")

print("\nTEST 11: GA Convergence Visualization")
plot_convergence(history)

print("\nTE GJITHA TESTET KALUAN!")

