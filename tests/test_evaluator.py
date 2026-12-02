
import numpy as np
from src.evaluation.spoc_esa import create_problem

print("TEST 1: Krijimi i evaluatorit")

udp = create_problem("beginner", verbose=True)

print("\nTEST 2: Numri i sateliteve")
print("Satellites:", udp.n_sat)
assert udp.n_sat == 5

print("\nTEST 3: Numri i variablave")
lower, upper = udp.get_bounds()

print("Variables:", len(lower))
assert len(lower) == 30
assert len(upper) == 30

print("\nTEST 4: Llogaritja e fitness")

solution = np.random.uniform(lower, upper)
fitness = udp.fitness(solution)

print("Lower bounds:", np.min(lower), np.max(lower))
print("Upper bounds:", np.min(upper), np.max(upper))

zero_solution = np.zeros(30)
zero_fitness = udp.fitness(zero_solution)

print("Fitness for zero solution:", zero_fitness)

print("Fitness:", fitness)
assert len(fitness) == 1
assert np.isfinite(fitness[0])

print("\nTEST 5: Krahasimi i zgjidhjeve")

for i in range(5):
    solution = np.random.uniform(-0.1, 0.1, 30)
    fitness = udp.fitness(solution)
    print(f"Solution {i + 1}: {fitness[0]}")

print("\nTEST 6: Kontrolli i perseritshmerise")

solution = np.zeros(30)

f1 = udp.fitness(solution)
f2 = udp.fitness(solution)

print("Fitness 1:", f1)
print("Fitness 2:", f2)

assert np.allclose(f1, f2)

print("\nTE GJITHA TESTET KALUAN!")
