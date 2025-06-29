import matplotlib.pyplot as plt
import numpy as np

from generative_social_choice.utils.helper_functions import get_base_dir_path
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch


def main():
    # Function to create and save the legend
    def create_legend(labels, frequencies, filename):
        # Set up color map for the legend
        color_map = LinearSegmentedColormap.from_list(
            "", ["#061B5F", "#eaeaf3"]
        )  # Dark to light gradient
        # Create a list of legend handles with the formatted labels (no numbers)
        legend_handles = [
            Patch(facecolor=color_map(i / (len(frequencies) - 1)), label=f"{labels[i]}")
            for i in range(len(labels))
        ]

        # Create and save the legend figure
        legend_fig, legend_ax = plt.subplots(figsize=(12, 1))
        legend_ax.axis("off")  # Hide the axes for the legend figure
        legend_fig.legend(
            handles=legend_handles,
            loc="center",
            bbox_to_anchor=(0.5, 0.5),
            title="How well does your assigned statement represent you?",
            ncol=4,  # Display the legend in one line with 7 columns
            fontsize=16,
            title_fontsize=15,
            frameon=True,  # Add a border around the legend box
        )
        legend_fig.savefig(filename, bbox_inches="tight")
        plt.close(legend_fig)

    # Update the pie chart function to use round brackets
    def create_pie_chart_with_brackets(frequencies, labels, filename):
        # Normalize frequencies to get percentages, including zero values
        total_responses = sum(frequencies)
        level_frequencies = [
            freq / total_responses * 100 for freq in frequencies
        ]  # Convert to percentages

        # Filter out levels with zero data for the pie chart but keep them for the annotations
        filtered_labels = [
            f"{label} ({freq:.0f}%)"
            for label, freq in zip(labels, level_frequencies)
            if freq > 0
        ]
        filtered_data = [
            freq / 100 for freq in level_frequencies if freq > 0
        ]  # Convert back to decimal for pie chart

        # Set up color map for the pie chart, ensuring that the highest levels have the darkest colors
        color_map = LinearSegmentedColormap.from_list(
            "", ["#061B5F", "#eaeaf3"]
        )  # Dark to light gradient
        # Assign colors to match the order of the satisfaction levels from highest to lowest
        colors = [
            color_map(i / (len(frequencies) - 1)) for i in range(len(filtered_data))
        ]

        # Create the pie chart with clockwise ordering and ensuring "Exceptionally" is at the top-center
        fig, ax = plt.subplots(figsize=(12, 6), subplot_kw=dict(aspect="equal"))
        wedges, _ = ax.pie(
            filtered_data,
            colors=colors,
            wedgeprops=dict(width=0.5, edgecolor="white", linewidth=1.5),
            startangle=180,
            counterclock=False,
        )  # Adjusted start angle for top-center positioning

        # Annotations for pie chart segments
        kw = dict(arrowprops=dict(arrowstyle="-"), zorder=0, va="center")
        for i, p in enumerate(wedges):
            ang = (p.theta2 - p.theta1) / 2.0 + p.theta1
            y = np.sin(np.deg2rad(ang))
            x = np.cos(np.deg2rad(ang))
            horizontalalignment = {-1: "right", 1: "left"}[int(np.sign(x))]
            connectionstyle = f"angle,angleA=0,angleB={ang}"
            kw["arrowprops"].update({"connectionstyle": connectionstyle})
            ax.annotate(
                filtered_labels[i],
                xy=(x, y),
                xytext=(1.2 * np.sign(x), 1.2 * y),
                horizontalalignment=horizontalalignment,
                fontsize=18,
                **kw,
            )

        # Save the pie chart
        plt.savefig(filename, bbox_inches="tight")
        plt.close(fig)

    labels = [
        "Exceptionally",
        "Excellently",
        "Very Well",
        "Well",
        "Moderately",
        "Poorly",
        "Very Poorly",
    ]
    our_slate_frequencies = [54, 30, 10, 5, 1, 0, 0]
    one_shot_frequencies = [50, 28, 13, 6, 2, 1, 0]
    # Data for the first chart (our slate)
    create_pie_chart_with_brackets(
        our_slate_frequencies,
        labels,
        get_base_dir_path() / "plots/" / "figure05_validation_piechart_our_slate.pdf",
    )

    # Data for the second chart (one shot)
    create_pie_chart_with_brackets(
        one_shot_frequencies,
        labels,
        get_base_dir_path() / "plots/" / "figure05_validation_piechart_one_shot.pdf",
    )

    # Save the legend as a separate file without numbers
    create_legend(
        labels,
        our_slate_frequencies,
        get_base_dir_path() / "plots/" / "figure05_validation_piechart_legend.pdf",
    )


if __name__ == "__main__":
    main()
