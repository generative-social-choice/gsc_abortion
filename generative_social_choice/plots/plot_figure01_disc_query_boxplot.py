## imports
import ast
import pandas as pd
import seaborn as sns

from generative_social_choice.utils.helper_functions import get_base_dir_path


def main():
    log_dir = (
        get_base_dir_path()
        / "data/llm_data/2024-08-16-08:56:56_validate_queries_pure_fewshot_abortion_generation_20240808/"
    )
    df = pd.read_csv(log_dir / "logs.csv")
    df["full_dist"] = df["full_dist"].map(ast.literal_eval)

    # Set the style to have a clean white background without grid lines
    sns.set_style("white")  # Minimalistic style

    # Create the plot with updated settings for a more polished look
    plot = sns.catplot(
        data=df,
        x="correct_choice",
        y="choice",
        kind="box",
        color="#5373cb",  # Set the main color for the boxplot
        showmeans=True,
        meanprops={"markerfacecolor": "tab:red", "markeredgecolor": "white"},
        height=6,  # Adjust the height for a better aspect ratio
        aspect=1.5,  # Adjust the aspect ratio to avoid the square look
        width=0.4,  # Slightly decrease the width of the bars
        linewidth=1.2,  # Thicker lines for a more polished look
        showfliers=True,  # Show the outliers
        flierprops={
            "marker": "+",
            "color": "gray",
            "alpha": 0.5,
            "markersize": 4,
        },  # Cross markers for outliers with transparency and smaller size
    )

    # Increase axis title sizes
    plot.set_axis_labels(
        "Ground-Truth Rating", "Predicted Rating", fontsize=20
    )  # Larger font size for axis labels

    # Increase tick size
    plot.ax.tick_params(axis="both", which="major", labelsize=14)  # Increase tick size

    # Ensure the x-axis shows integer labels
    plot.set(xticks=range(7))
    plot.ax.set_xticklabels(range(7))  # Force integer labels`

    # Remove the default grid to make it cleaner
    sns.despine()

    # Save the plot as a PDF with the updated file name (_V4 suffix)
    plot.savefig(get_base_dir_path() / "plots/" / "figure01_disc_query_boxplot.pdf")


if __name__ == "__main__":
    main()
