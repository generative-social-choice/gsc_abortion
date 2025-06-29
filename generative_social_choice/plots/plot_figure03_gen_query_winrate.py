## imports
import ast
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from generative_social_choice.utils.helper_functions import get_base_dir_path


def main():
    log_dir = (
        get_base_dir_path()
        / "data/llm_data/2024-08-16-08:56:56_validate_queries_pure_fewshot_abortion_generation_20240808/"
    )
    df = pd.read_csv(log_dir / "logs.csv")
    df["full_dist"] = df["full_dist"].map(ast.literal_eval)

    x_labels = [
        "Best of 5",
        "Best of 4",
        "Best of 3",
        "Best of 2",
        "Single run",
    ]  # Flipped order
    win_rates = [80.2, 79.0, 76.3, 71.1, 61.1]  # Flipped win rates
    confidence_intervals = [
        (77.6, 82.6),
        (76.4, 81.4),
        (73.6, 78.9),
        (68.2, 73.8),
        (58.0, 64.1),
    ]  # Corresponding intervals

    # Calculate error values for the confidence intervals
    error_lower = [win - ci[0] for win, ci in zip(win_rates, confidence_intervals)]
    error_upper = [ci[1] - win for win, ci in zip(win_rates, confidence_intervals)]
    errors = [error_lower, error_upper]

    # Set the style to have a clean white background without grid lines
    sns.set_style("white")

    # Create the plot
    fig, ax = plt.subplots()

    # Plot horizontal dots with error bars
    ax.errorbar(
        win_rates,
        x_labels,
        xerr=errors,
        fmt="o",
        markersize=8,
        color="#5373cb",  # Larger dot size for emphasis
        ecolor="gray",
        capsize=5,
        capthick=2,
        elinewidth=2,  # Error bar settings
    )

    # Insert a dashed vertical line at 20%
    ax.axvline(x=20, color="gray", linestyle="--", linewidth=1.5)

    # Optionally shade the area to the left of the 20% line
    ax.axvspan(0, 20, color="gray", alpha=0.1)

    # Set axis labels with larger font size
    ax.set_xlabel("Win Rate (%)", fontsize=16)
    ax.set_ylabel("LLM Generations", fontsize=16)

    # Set the x-axis to start from 0
    ax.set_xlim(0, 90)  # Adjust the x-axis limits for better visibility
    ax.tick_params(axis="both", which="major", labelsize=14)

    # Remove the top and right borders for a cleaner look
    sns.despine()

    # Save the plot as a PDF with a descriptive name
    plt.tight_layout()
    fig.savefig(
        get_base_dir_path() / "plots/" / "figure03_gen_query_winrate.pdf",
        bbox_inches="tight",
    )


if __name__ == "__main__":
    main()
