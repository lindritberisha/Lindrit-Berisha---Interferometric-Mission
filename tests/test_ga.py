
import numpy as np
import pytest

from src.evaluation.spoc_esa import create_problem
from src.optimization.solver_ga import (
    initialize_population,
    evaluate_population,
    get_best_individual,
    tournament_selection,
    arithmetic_crossover,
    gaussian_mutation,
    run_ga
)


@pytest.fixture(scope="module")
def problem():
    return create_problem("beginner", verbose=False)


@pytest.fixture
def bounds(problem):
    lower, upper = problem.get_bounds()
    return lower, upper


@pytest.fixture
def population(bounds):
    lower, upper = bounds

    return initialize_population(
        np.maximum(lower, -0.1),
        np.minimum(upper, 0.1),
        pop_size=10,
        seed=42
    )


def test_population_initialization(population):
    assert population.shape == (10, 30)


def test_population_within_bounds(population, bounds):
    lower, upper = bounds

    assert np.all(population >= lower)
    assert np.all(population <= upper)


def test_population_evaluation(problem, population):
    fitness_values = evaluate_population(problem, population)

    assert len(fitness_values) == 10
    assert np.all(np.isfinite(fitness_values))


def test_get_best_individual(population):
    fitness_values = np.array(
        [-0.1, -0.3, -0.2, -0.15, -0.25,
         -0.05, -0.12, -0.18, -0.22, -0.08]
    )

    best_individual, best_fitness = get_best_individual(
        population,
        fitness_values
    )

    assert best_fitness == np.min(fitness_values)
    assert np.array_equal(best_individual, population[1])


def test_tournament_selection(population):
    fitness_values = evaluate_population(
        create_problem("beginner", verbose=False),
        population
    )

    rng = np.random.default_rng(42)

    parent = tournament_selection(
        population,
        fitness_values,
        tournament_size=3,
        rng=rng
    )

    assert parent.shape == (30,)
    assert any(np.array_equal(parent, ind) for ind in population)


def test_arithmetic_crossover(population):
    parent1 = population[0]
    parent2 = population[1]

    child1, child2 = arithmetic_crossover(
        parent1,
        parent2,
        crossover_prob=1.0,
        rng=np.random.default_rng(42)
    )

    assert child1.shape == (30,)
    assert child2.shape == (30,)
    assert np.allclose(child1 + child2, parent1 + parent2)


def test_gaussian_mutation(population, bounds):
    lower, upper = bounds

    child = gaussian_mutation(
        population[0],
        np.maximum(lower, -0.1),
        np.minimum(upper, 0.1),
        mutation_prob=1.0,
        mutation_sigma=0.05,
        rng=np.random.default_rng(42)
    )

    assert child.shape == (30,)
    assert np.all(child >= np.maximum(lower, -0.1))
    assert np.all(child <= np.minimum(upper, 0.1))



def test_run_ga(problem, monkeypatch):
    from src.optimization import solver_ga

    # Prevent test execution from modifying results.log
    monkeypatch.setattr(
        solver_ga,
        "save_results",
        lambda *args, **kwargs: None
    )

    best_solution, best_fitness, history = solver_ga.run_ga(
        problem,
        pop_size=10,
        generations=3,
        crossover_prob=0.9,
        mutation_prob=0.25,
        mutation_sigma=0.05,
        tournament_size=3,
        elitism=1,
        search_scale=0.1,
        seed=42,
        problem_name="Test"
    )

    assert best_solution.shape == (30,)
    assert np.isfinite(best_fitness)
    assert len(history) == 4

    assert all(
        history[i + 1] <= history[i]
        for i in range(len(history) - 1)
    )

