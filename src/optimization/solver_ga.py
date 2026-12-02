import numpy as np


def initialize_population(lower_bounds, upper_bounds, pop_size, seed=None):
    """
    Krijon popullaten fillestare brenda kufijve te evaluatorit.
    """
    lower_bounds = np.asarray(lower_bounds, dtype=float)
    upper_bounds = np.asarray(upper_bounds, dtype=float)

    if lower_bounds.shape != upper_bounds.shape:
        raise ValueError("Lower dhe upper bounds duhet te kene te njejten forme.")

    if np.any(lower_bounds > upper_bounds):
        raise ValueError("Lower bounds nuk mund te jene me te medha se upper bounds.")

    if pop_size < 2:
        raise ValueError("Popullata duhet te kete se paku 2 individe.")

    rng = np.random.default_rng(seed)

    population = rng.uniform(
        lower_bounds,
        upper_bounds,
        size=(pop_size, len(lower_bounds))
    )

    return population


def evaluate_population(udp, population):
    """
    Llogarit fitness per secilin individ te popullates.
    """
    fitness_values = []

    for individual in population:
        fitness = udp.fitness(individual)
        fitness_values.append(float(fitness[0]))

    return np.array(fitness_values)


def get_best_individual(population, fitness_values):
    """
    Kthen individin me fitness me te vogel.
    """
    best_index = np.argmin(fitness_values)

    best_individual = population[best_index].copy()
    best_fitness = fitness_values[best_index]

    return best_individual, best_fitness
