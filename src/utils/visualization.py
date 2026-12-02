import matplotlib.pyplot as plt
from pathlib import Path


def plot_convergence(history):
    if not history:
        raise ValueError("History nuk mund te jete bosh.")

    plt.figure(figsize=(10, 5))

    plt.plot(
        range(len(history)),
        history,
        marker="o",
        linewidth=2,
        label="Best Fitness"
    )

    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title("Genetic Algorithm Convergence")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    # Ruajtja e grafikut
    output_path = Path("plots/ga_convergence.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path, dpi=300)
    plt.show()
    plt.close()

    print(f"Grafiku u ruajt ne: {output_path}")
