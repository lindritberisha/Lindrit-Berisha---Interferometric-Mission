
import numpy as np
import pytest

from src.evaluation.spoc_esa import create_problem


@pytest.fixture(scope="module")
def udp():
    return create_problem("beginner", verbose=False)


def test_evaluator_creation(udp):
    assert udp is not None


def test_number_of_satellites(udp):
    assert udp.n_sat == 5


def test_number_of_variables(udp):
    lower, upper = udp.get_bounds()

    assert len(lower) == 30
    assert len(upper) == 30


def test_fitness_calculation(udp):
    lower, upper = udp.get_bounds()

    solution = np.random.default_rng(42).uniform(lower, upper)
    fitness = udp.fitness(solution)

    assert len(fitness) == 1
    assert np.isfinite(fitness[0])


def test_zero_solution_fitness(udp):
    fitness = udp.fitness(np.zeros(30))

    assert len(fitness) == 1
    assert np.isfinite(fitness[0])


def test_fitness_reproducibility(udp):
    solution = np.zeros(30)

    fitness1 = udp.fitness(solution)
    fitness2 = udp.fitness(solution)

    assert np.allclose(fitness1, fitness2)
