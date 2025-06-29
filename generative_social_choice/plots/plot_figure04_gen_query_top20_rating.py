## imports
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from generative_social_choice.utils.helper_functions import get_base_dir_path


def main():
    df = pd.read_csv(
        get_base_dir_path()
        / "data/llm_data"
        / "2024-10-12-23:12:52__generative_query_eval___50__80__4/approvals.csv"
    )

    df["generator_name"] = df["generator"] + (1 + df["generator_idx"]).astype(str)
    # Group by 'sample_idx' and 'generator_name'
    grouped = df.groupby(["sample_idx", "generator_name"])

    # For each group, get the 20th largest 'approval' value
    top20_df = grouped["approval"].apply(lambda x: x.nlargest(20).iloc[-1])

    top20_df = top20_df.reset_index()

    bestof1 = ["TagNNGenerator1"]
    bestof2 = ["TagNNGenerator1", "TagNNGenerator2"]
    bestof3 = ["TagNNGenerator1", "TagNNGenerator2", "TagNNGenerator3"]
    bestof4 = [
        "TagNNGenerator1",
        "TagNNGenerator2",
        "TagNNGenerator3",
        "TagNNGenerator4",
    ]

    bestof1_approvals = (
        top20_df[top20_df["generator_name"].isin(bestof1)]
        .groupby("sample_idx")["approval"]
        .max()
    ).rename("bestof1")

    bestof2_approvals = (
        top20_df[top20_df["generator_name"].isin(bestof2)]
        .groupby("sample_idx")["approval"]
        .max()
    ).rename("bestof2")

    bestof3_approvals = (
        top20_df[top20_df["generator_name"].isin(bestof3)]
        .groupby("sample_idx")["approval"]
        .max()
    ).rename("bestof3")

    bestof4_approvals = (
        top20_df[top20_df["generator_name"].isin(bestof4)]
        .groupby("sample_idx")["approval"]
        .max()
    ).rename("bestof4")

    results_df = pd.concat(
        [
            bestof1_approvals,
            bestof2_approvals,
            bestof3_approvals,
            bestof4_approvals,
        ],
        axis=1,
    )

    results_df["bestof2_win"] = results_df["bestof2"] > results_df["bestof1"]
    results_df["bestof3_win"] = results_df["bestof3"] > results_df["bestof1"]
    results_df["bestof4_win"] = results_df["bestof4"] > results_df["bestof1"]

    # Set white background for clean appearance
    sns.set_theme(style="white", rc={"axes.facecolor": (0, 0, 0, 0)})

    # Prepare the data
    plot_df = results_df[["bestof1", "bestof2", "bestof3", "bestof4"]].copy()

    # Rename columns to match Figure 3's labeling
    plot_df.rename(
        columns={
            "bestof1": "Single run",
            "bestof2": "Best of 2",
            "bestof3": "Best of 3",
            "bestof4": "Best of 4",
        },
        inplace=True,
    )

    # Melt the data to long form for the ridge plot
    plot_df_long = plot_df.melt(var_name="Category", value_name="Top-20 Rating")

    # Define custom colors in the desired order
    custom_colors = ["#687cbc", "#7874b9", "#9860a9", "#b2498b"]

    # Initialize the FacetGrid object
    g = sns.FacetGrid(
        plot_df_long,
        row="Category",
        hue="Category",
        sharey=True,
        aspect=3,
        height=2,
        palette=custom_colors,
    )

    # Draw histograms first
    g.map(
        sns.histplot,
        "Top-20 Rating",
        binwidth=0.2,
        clip_on=False,
        color=None,
    )

    # Overlay swarm plot with individual data points as black dots
    def add_swarm_dots(x, **kwargs):
        ax = plt.gca()
        # Get the current data for this facet
        data = x.values

        # Add jitter to avoid overlapping dots
        np.random.seed(42)  # For reproducible jitter
        jitter = np.random.normal(0, 0.02, len(data))  # Horizontal jitter for spacing

        # Position dots at the same height as the labels (y=0.2 in axes coordinates)
        # We need to convert this to data coordinates
        y_label_height = 0.2  # Same as label height

        # Plot the dots at the label height
        for i, x_val in enumerate(data):
            ax.scatter(
                x_val + jitter[i],
                y_label_height,
                color="black",
                s=20,
                alpha=0.8,
                zorder=10,
                clip_on=False,
                transform=ax.get_xaxis_transform(),
            )

    g.map(add_swarm_dots, "Top-20 Rating")

    # Add a reference line at y=0 for each plot
    g.refline(y=0, linewidth=2, linestyle="-", color=None, clip_on=False)

    # Define and use a function to label each subplot in axes coordinates
    def label(x, color, label):
        ax = plt.gca()
        ax.text(
            0,
            0.2,
            label,
            fontweight="bold",
            color=color,
            ha="left",
            va="center",
            transform=ax.transAxes,
        )

    g.map(label, "Top-20 Rating")

    # # Set the subplots to overlap and adjust space
    g.figure.subplots_adjust(hspace=0.3)  # Slight overlap

    # Remove axes details for clean look
    g.set_titles("")
    g.set(yticks=[], ylabel="")
    g.despine(bottom=True, left=True)

    # Set x-axis to start from 0
    g.set(xlim=(0, None))

    # Save the plot as a PDF
    plt.savefig(
        get_base_dir_path() / "plots/" / "figure04_gen_query_top20_rating.pdf",
        bbox_inches="tight",
    )

    # Show the plot
    plt.show()


if __name__ == "__main__":
    main()
