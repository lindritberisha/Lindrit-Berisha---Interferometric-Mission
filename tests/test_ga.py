from src.evaluation.spoc_esa import (create_problem, propagate_formation)
from src.optimization.solver_ga import (
    initialize_population,
    evaluate_population,
    get_best_individual
)
import numpy as np


print("TEST 1: Krijimi i evaluatorit")

udp = create_problem("beginner", verbose=False)

lower, upper = udp.get_bounds()

print("TEST 2: Inicializimi i popullates")

population = initialize_population(
    np.maximum(lower, -0.1),
    np.minimum(upper, 0.1),
    pop_size=10,
    seed=42
)

print("Population shape:", population.shape)
assert population.shape == (10, 30)

print("\nTEST 6: Kontrollimi i sateliteve pas propagimit")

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

print("TEST 3: Kontrollimi i kufijve")

assert (population >= lower).all()
assert (population <= upper).all()

print("TEST 4: Vleresimi i popullates")

fitness_values = evaluate_population(udp, population)

print("Minimum fitness:", np.min(fitness_values))
print("Maximum fitness:", np.max(fitness_values))
print("Unique fitness values:", np.unique(fitness_values))

print("Fitness values:", fitness_values)
assert len(fitness_values) == 10

print("TEST 5: Gjetja e individit me te mire")

best_individual, best_fitness = get_best_individual(
    population,
    fitness_values
)

print("Best fitness:", best_fitness)
assert best_individual.shape == (30,)

print("\nTE GJITHA TESTET KALUAN!")
