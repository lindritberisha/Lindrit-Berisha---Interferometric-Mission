# Kaggle Experiment Results – Intermediate

## Configuration

| Parameter | Value |
|---|---:|
| Population size | 50 |
| Generations | 100 |
| Crossover probability | 1.0 |
| Mutation probability | 0.25 |
| Mutation sigma | 0.05 |
| Tournament size | 5 |
| Elitism | 1 |
| Search scale | 0.5 |
| Seeds | 1, 10, 25, 42, 100 |

## Results

| Seed | Best fitness | Execution time (s) |
|---:|---:|---:|
| 1 | -0.2468768590 | 15.82 |\n| 10 | -0.2682926829 | 15.48 |\n| 25 | -0.2444973230 | 15.89 |\n| 42 | -0.2932778108 | 15.43 |\n| 100 | -0.2456870910 | 15.58 |\n

## Summary

- Best result: **-0.2932778108** (seed **42**)
- Mean fitness: **-0.2597263534**
- Sample standard deviation: **0.0211731909**
- Mean execution time: **15.64 seconds**

Lower (more negative) fitness is better for the objective as implemented in this project.

## Files

- `notebooks/ESA_SpOC3_Kaggle_Experiments.ipynb`: Kaggle experiment notebook
- `results/kaggle/intermediate_seed_experiments.csv`: results for all seeds
- `results/kaggle/best_solution_intermediate_kaggle.npy`: best chromosome (seed 42)
- `results/kaggle/best_history_intermediate_kaggle.npy`: convergence history for seed 42
- `plots/kaggle/intermediate_fitness_by_seed.png`: comparison across seeds
- `plots/kaggle/intermediate_best_convergence.png`: best-run convergence

## Reproducibility note

These are the results recorded by the Kaggle notebook execution. Runtime and fitness may differ from local runs if source code, dependency versions, or execution environment differ.
