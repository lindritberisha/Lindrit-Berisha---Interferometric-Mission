import numpy as np
from datetime import datetime
from pathlib import Path
import time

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

def save_results(
    best_fitness,
    execution_time,
    parameters,
    log_file="results.log"
):
    log_path = Path(log_file)

    with log_path.open("a", encoding="utf-8") as file:
        file.write("\n" + "=" * 60 + "\n")
        file.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        for key, value in parameters.items():
            file.write(f"{key}: {value}\n")

        file.write(f"Best fitness: {best_fitness:.10f}\n")
        file.write(f"Execution time: {execution_time:.2f} seconds\n")
        file.write("=" * 60 + "\n")

def run_ga(
    udp,
    pop_size=20,
    generations=10,
    crossover_prob=0.9,
    mutation_prob=0.15,
    mutation_sigma=0.05,
    tournament_size=3,
    elitism=1,
    search_scale=0.1,
    seed=None,
    problem_name="Beginner"
):
    start_time = time.time()
    if pop_size < 2:
        raise ValueError("pop_size duhet te jete se paku 2.")
    if generations < 1:
        raise ValueError("generations duhet te jete se paku 1.")
    if not 1 <= tournament_size <= pop_size:
        raise ValueError("tournament_size duhet te jete nga 1 deri ne pop_size.")
    if not 0 <= elitism < pop_size:
        raise ValueError("elitism duhet te jete nga 0 deri ne pop_size-1.")
    if search_scale <= 0:
        raise ValueError("search_scale duhet te jete pozitiv.")

    rng = np.random.default_rng(seed)

    # Kufijte zyrtare te evaluatorit
    lower_bounds, upper_bounds = udp.get_bounds()
    lower_bounds = np.asarray(lower_bounds, dtype=float)
    upper_bounds = np.asarray(upper_bounds, dtype=float)

    # Zona fillestare e kerkimit
    search_lower = np.maximum(lower_bounds, -search_scale)
    search_upper = np.minimum(upper_bounds, search_scale)

    # Krijimi dhe vleresimi i popullates fillestare
    population = initialize_population(
        search_lower, search_upper, pop_size, seed=seed
    )
    fitness_values = evaluate_population(udp, population)

    best_individual, best_fitness = get_best_individual(
        population, fitness_values
    )

    history = [best_fitness]

    for generation in range(generations):
        # Renditja sipas fitness-it (me i vogli eshte me i miri)
        sorted_indices = np.argsort(fitness_values)

        new_population = []

        # Elitizmi: ruajme individet me te mire
        for index in sorted_indices[:elitism]:
            new_population.append(population[index].copy())

        # Gjenerimi i popullates se re
        while len(new_population) < pop_size:
            parent1 = tournament_selection(
                population, fitness_values, tournament_size, rng
            )
            parent2 = tournament_selection(
                population, fitness_values, tournament_size, rng
            )

            child1, child2 = arithmetic_crossover(
                parent1, parent2, crossover_prob, rng
            )

            child1 = gaussian_mutation(
                child1,
                search_lower,
                search_upper,
                mutation_prob,
                mutation_sigma,
                rng
            )

            new_population.append(child1)

            if len(new_population) < pop_size:
                child2 = gaussian_mutation(
                    child2,
                    search_lower,
                    search_upper,
                    mutation_prob,
                    mutation_sigma,
                    rng
                )
                new_population.append(child2)

        population = np.array(new_population)
        fitness_values = evaluate_population(udp, population)

        generation_best, generation_fitness = get_best_individual(
            population, fitness_values
        )

        # Ruajme zgjidhjen me te mire te gjetur deri tani
        if generation_fitness < best_fitness:
            best_individual = generation_best.copy()
            best_fitness = generation_fitness

        history.append(best_fitness)

        print(
            f"Generation {generation + 1}/{generations} | "
            f"Best fitness: {best_fitness:.10f}"
        )

    execution_time = time.time() - start_time

    parameters = {
        "Problem": problem_name,
        "Population size": pop_size,
        "Generations": generations,
        "Crossover probability": crossover_prob,
        "Mutation probability": mutation_prob,
        "Mutation sigma": mutation_sigma,
        "Tournament size": tournament_size,
        "Elitism": elitism,
        "Search scale": search_scale,
        "Seed": seed,
        "Problem name": problem_name
    }

    save_results(best_fitness, execution_time, parameters)

    return best_individual, best_fitness, history
