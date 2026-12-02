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


def tournament_selection(population, fitness_values, tournament_size=3, rng=None):
    """
    Zgjedh nje individ permes Tournament Selection.
    Fitness me i vogel eshte me i mire.
    """
    if rng is None:
        rng = np.random.default_rng()

    indices = rng.choice(
        len(population),
        size=tournament_size,
        replace=False
    )

    winner_index = indices[np.argmin(fitness_values[indices])]

    return population[winner_index].copy()


def arithmetic_crossover(parent1, parent2, crossover_prob=0.9, rng=None):
    """
    Krijon dy pasardhes permes Arithmetic Crossover.
    """
    if rng is None:
        rng = np.random.default_rng()

    child1 = parent1.copy()
    child2 = parent2.copy()

    if rng.random() < crossover_prob:
        alpha = rng.random(len(parent1))

        child1 = alpha * parent1 + (1 - alpha) * parent2
        child2 = alpha * parent2 + (1 - alpha) * parent1

    return child1, child2


def gaussian_mutation(
    individual,
    lower_bounds,
    upper_bounds,
    mutation_prob=0.15,
    mutation_sigma=0.05,
    rng=None
):
    """
    Aplikon Gaussian Mutation dhe respekton kufijte e variablave.
    """
    if rng is None:
        rng = np.random.default_rng()

    mutated = individual.copy()

    ranges = upper_bounds - lower_bounds
    mask = rng.random(len(mutated)) < mutation_prob

    noise = rng.normal(
        loc=0.0,
        scale=mutation_sigma * ranges,
        size=len(mutated)
    )

    mutated[mask] += noise[mask]

    mutated = np.clip(mutated, lower_bounds, upper_bounds)

    return mutated
