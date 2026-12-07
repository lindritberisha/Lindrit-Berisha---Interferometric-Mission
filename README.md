# ESA SpOC3 – Interferometric Mission

## Overview

This project implements a Genetic Algorithm (GA) approach to the ESA SpOC3 Interferometric Mission challenge.

The objective is to optimize satellite configurations by maximizing the fitness returned by the official mission evaluator. The implementation uses Python, Heyoka and PyGMO-related optimization tools.

The project supports three difficulty levels:

- **Beginner** – 5 satellites, DRO configuration.
- **Intermediate** – 40 satellites, DRO configuration.
- **Hard** – 40 satellites, HALO configuration.

## Project Structure

```text

Lindrit-Berisha---Interferometric-Mission/
│
├── .vscode/
│   └── settings.json
│
├── data/
│   ├── nebula.jpg
│   └── star.jpg
│
├── notebooks/
│   └── ESA_SpOC3_Kaggle_Experiments.ipynb
│
├── plots/
│   ├── ga_convergence.png
│   ├── hard_satellite_configuration.png
│   ├── intermediate_best_convergence.png
│   ├── intermediate_fitness_by_seed.png
│   ├── reconstruction_xy.png
│   ├── reconstruction_xz.png
│   └── reconstruction_yz.png
│
├── results/
│   ├── best_solution_hard.npy
│   │
│   └── kaggle/
│       ├── best_history_intermediate_kaggle.npy
│       ├── best_solution_intermediate_kaggle.npy
│       ├── intermediate_seed_experiments.csv
│       └── KAGGLE_RESULTS.md
│
├── src/
│   ├── evaluation/
│   │   └── spoc_esa.py
│   │
│   ├── optimization/
│   │   └── solver_ga.py
│   │
│   └── utils/
│       └── visualization.py
│
├── tests/
│   ├── test_evaluator.py
│   └── test_ga.py
│
├── .gitignore
├── main.py
├── pytest.ini
├── README.md
├── requirements.txt
└── results.log

```

## Methodology

The optimization process uses a Genetic Algorithm with the following operations:

1. **Population initialization** – generates an initial population of candidate satellite configurations.
2. **Fitness evaluation** – evaluates each candidate using the ESA mission evaluator.
3. **Tournament selection** – selects individuals for reproduction.
4. **Crossover** – combines parent solutions to produce offspring.
5. **Mutation** – introduces random changes to candidate solutions.
6. **Elitism** – preserves the best individuals between generations.

The algorithm tracks the best fitness throughout the optimization process and saves the best solution.

**Note:** The objective function is represented using negative fitness values. A lower (more negative) value indicates a better result in this implementation.

## Genetic Algorithm Configuration

The configurations used in `main.py` are:

| Parameter             | Beginner | Intermediate | Hard |
| --------------------- | -------: | -----------: | ---: |
| Population size       |       50 |           50 |   50 |
| Generations           |       50 |          100 |  150 |
| Crossover probability |      0.9 |          1.0 |  0.8 |
| Mutation probability  |     0.25 |         0.25 | 0.25 |
| Mutation sigma        |     0.10 |         0.05 | 0.05 |
| Tournament size       |        3 |            5 |    5 |
| Elitism               |        1 |            1 |    1 |
| Search scale          |      0.4 |          0.5 |  0.4 |
| Random seed           |       42 |           42 |   42 |

## Installation

Clone the repository:

```bash
git clone https://github.com/lindritberisha/Lindrit-Berisha---Interferometric-Mission.git
cd Lindrit-Berisha---Interferometric-Mission
```

Create and activate a Conda environment:

```bash
conda create -n interferometric python=3.12
conda activate interferometric
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Open `main.py` and select the desired difficulty level:

```python
LEVEL = "hard"  # beginner / intermediate / hard
```

Run the optimization:

```bash
python main.py
```

After execution, the program saves the best solution in the `results/` directory and generates convergence and satellite visualization plots.

The image reconstruction simulation currently uses `data/nebula.jpg`.

## Kaggle Experiments

Additional experiments were conducted in Kaggle to evaluate the Intermediate configuration across five random seeds:

`1, 10, 25, 42, 100`

### Intermediate Results

| Seed |      Best Fitness |
| ---: | ----------------: |
|    1 |     -0.2468768590 |
|   10 |     -0.2682926829 |
|   25 |     -0.2444973230 |
|   42 | **-0.2932778108** |
|  100 |     -0.2456870910 |

**Best result:** -0.2932778108 (seed 42)

**Mean fitness:** -0.2597263534

**Standard deviation:** 0.0211731909

The experiments and their convergence behavior are documented in the Kaggle notebook and the `results/kaggle/` directory.


### Hard Optimization Results

The Hard configuration was evaluated locally using 40 satellites and 150 generations.

| Seed | Best Fitness |
|---:|---:|
| 42 | -0.3254015467 |
| 25 | **-0.3265913147** |

The best recorded Hard result was **-0.3265913147** using seed 25.

The default configuration in `main.py` uses seed 42.


## Visualizations

The project includes:

- Genetic Algorithm convergence plots.
- Optimized satellite configuration.
- Image reconstruction visualizations across the XY, XZ and YZ planes.
- Intermediate-level fitness comparison across random seeds.


## Running Tests

The project includes automated tests for the evaluator and Genetic Algorithm components.

Run all tests using:

```bash
python -m pytest -v
```

The tests cover:

- Evaluator initialization and fitness calculation.
- Satellite and variable dimensions.
- Population initialization and evaluation.
- Tournament selection.
- Arithmetic crossover.
- Gaussian mutation.
- Genetic Algorithm execution and convergence history.


## Technologies

- Python 3.12
- NumPy
- SciPy
- Heyoka
- PyGMO
- Matplotlib
- Pandas
- Pillow
- Jupyter Notebook
- Kaggle

## Author

**Lindrit Berisha**

GitHub: [lindritberisha](https://github.com/lindritberisha)
