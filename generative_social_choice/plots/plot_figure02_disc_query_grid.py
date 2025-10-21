## imports
import ast
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt

from collections import Counter
from generative_social_choice.utils.helper_functions import get_base_dir_path
from typing import Tuple, Dict


def main():
    log_dir = (
        get_base_dir_path()
        / "data/llm_data/2024-08-16-08:56:56_validate_queries_pure_fewshot_abortion_generation_20240808/"
    )
    df = pd.read_csv(log_dir / "logs.csv")
    df["full_dist"] = df["full_dist"].map(ast.literal_eval)

    choice = df.pivot(
        columns="statement", index="agent_id", values=["choice", "correct_choice"]
    ).to_dict("records")
    statements = df["statement"].unique()

    def count_comparisons_and_accuracy(
        *, only_within_agent: bool = False, only_within_statement: bool = False
    ) -> Tuple[Dict[Tuple[int, int], Counter], float]:
        pairwise_comparisons = {(i, j): Counter() for i in range(7) for j in range(7)}

        for ag1 in range(len(choice)):
            for ag2 in range(len(choice)):
                if only_within_agent and ag1 != ag2:
                    continue
                for stmt1 in range(len(statements)):
                    for stmt2 in range(len(statements)):
                        if only_within_statement and stmt1 != stmt2:
                            continue
                        if ag1 == ag2 and stmt1 == stmt2:
                            continue
                        correct1, correct2 = (
                            int(choice[ag1][("correct_choice", statements[stmt1])]),
                            int(choice[ag2][("correct_choice", statements[stmt2])]),
                        )
                        predicted1, predicted2 = (
                            choice[ag1][("choice", statements[stmt1])],
                            choice[ag2][("choice", statements[stmt2])],
                        )
                        if predicted1 > predicted2:
                            comp = "i higher prediction"
                        elif predicted1 < predicted2:
                            comp = "j higher prediction"
                        else:
                            comp = "equal prediction"
                        pairwise_comparisons[(correct1, correct2)].update({comp: 1})

        # compute pairwise accuracy within the same agents
        right = 0.0
        total = 0.0
        for (correct_i, correct_j), counts in pairwise_comparisons.items():
            if (
                correct_i > correct_j
            ):  # ignore equal levels and don’t go through symmetric cases with i and j flipped
                total += sum(counts.values())
                right += counts["i higher prediction"]
                right += counts["equal prediction"] / 2

        return pairwise_comparisons, right / total

    with open(get_base_dir_path() / "plots" / "figure02_supp_data.txt", "w") as f:
        f.write("global pairwise accuracy: ")
        f.write(str(count_comparisons_and_accuracy()[1]))
        f.write("\n")

        f.write("within agent pairwise accuracy: ")
        f.write(str(count_comparisons_and_accuracy(only_within_agent=True)[1]))
        f.write("\n")

        f.write("within statement pairwise accuracy: ")
        f.write(str(count_comparisons_and_accuracy(only_within_statement=True)[1]))
        f.write("\n")

    pairwise_comparisons, _ = count_comparisons_and_accuracy()

    # Indices for matrix
    indices = range(7)

    # Create the plot
    fig, axes = plt.subplots(len(indices), len(indices), figsize=(5, 5))

    # Define colors for "i higher", "j higher", and "equal" cases
    colors = {
        "i higher prediction": "#cb5a6b",  # Updated color for i higher prediction
        "equal prediction": "#d3d3d3",  # Neutral gray for equal prediction and empty cells
        "j higher prediction": "#788ccc",  # Updated color for j higher prediction
    }

    for i in indices:
        for j in indices:
            ax = axes[i, j]

            # Set the ticks using LaTeX format without spaces
            if i == 0:
                ax.set_title(f"$y={j}$", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"$x={i}$", fontsize=10)

            # Remove x and y axis labels and ticks
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(-0.5, 0.5)
            ax.set_ylim(0, 1)

            # Remove borders for each cell
            for spine in ax.spines.values():
                spine.set_visible(False)

            if i > j:
                # Color empty cells with the new neutral gray color
                ax.set_facecolor("#f0f0f0")
                continue

            if sum(pairwise_comparisons[(i, j)].values()) < 16:
                ax.set_facecolor("#f0f0f0")
                continue

            if (i, j) in pairwise_comparisons:
                counts = pairwise_comparisons[(i, j)]
                total = sum(counts.values())

                if total > 0:
                    fractions = {k: v / total for k, v in counts.items()}

                    bottom = 0
                    for judgement in colors.keys():
                        if judgement in fractions:
                            ax.bar(
                                0,
                                fractions[judgement],
                                bottom=bottom,
                                color=colors[judgement],
                                width=1.0,
                                linewidth=0.0,  # Ensure no borders around individual bars
                            )
                            bottom += fractions[judgement]

                    # Display the total count in the center of the cell
                    ax.text(
                        0,
                        0.5,
                        str(total if i != j else total // 2),
                        ha="center",
                        va="center",
                        fontsize=10,
                    )

    # Adjust subplots to fit the plot area
    fig.subplots_adjust(hspace=0.2, wspace=0.2)
    plt.tight_layout()

    # Save the main plot as "all_comparisons_disc_abortion_generation_20240808_v2.pdf"
    fig.savefig(get_base_dir_path() / "plots/" / "figure02_disc_query_grid.pdf")

    # Create a separate legend figure with specified size
    legend_fig = plt.figure(figsize=(6, 0.5))
    legend_ax = legend_fig.add_subplot(111)
    legend_ax.axis("off")  # Hide the axes for the legend figure

    # Create the legend with three columns, displayed horizontally with a border around the legend box
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[label]) for label in colors]
    legend = legend_fig.legend(
        handles,
        [r"Prediction: $x > y$", r"Prediction: $x = y$", r"Prediction: $y > x$"],
        loc="center",
        ncol=3,  # Display the legend in three columns
        frameon=True,  # Added the border around the legend box
    )

    # Set the border color and style for the legend box
    legend.get_frame().set_linewidth(0.5)  # Thinner border to reduce prominence

    # Save the legend as a separate PDF
    legend_fig.savefig(
        get_base_dir_path() / "plots/" / "figure02_disc_query_grid_legend.pdf"
    )


if __name__ == "__main__":
    main()
