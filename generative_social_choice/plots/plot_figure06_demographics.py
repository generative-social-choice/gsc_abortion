## imports
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from generative_social_choice.utils.helper_functions import get_base_dir_path


def load_and_process_demographics_data(
    gen_clean_data_path,
    gen_demographics_data_path,
    val_demographics_data_path,
    id_conversion_path,
):
    # Load the datasets
    try:
        df = pd.read_csv(gen_clean_data_path)
        dem = pd.read_csv(gen_demographics_data_path)
        dem_val = pd.read_csv(val_demographics_data_path)
        id_conversion = pd.read_csv(id_conversion_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            "The demographics data is not included for privacy reasons."
        )

    # Create mapping from user_id to anon_user_id
    id_mapping = dict(zip(id_conversion["user_id"], id_conversion["anon_user_id"]))

    users = list(df.user_id.unique())

    # Convert user_ids in demographics data to anon_user_ids for matching
    dem["anon_participant_id"] = dem["Participant id"].map(id_mapping)
    dem = dem[dem["anon_participant_id"].isin(users)]

    # Ensure that the 'Age' column is numeric
    dem["Age"] = pd.to_numeric(dem["Age"], errors="coerce")
    dem_val["Age"] = pd.to_numeric(dem_val["Age"], errors="coerce")

    # Define the new age groups with a combined "55+" category
    age_bins = [0, 18, 25, 35, 45, 55, float("inf")]
    age_labels = ["Under 18", "18-24", "25-34", "35-44", "45-54", "55+"]

    # Add a new column 'Age Group' to both data frames with the categorized age groups
    dem["Age Group"] = pd.cut(dem["Age"], bins=age_bins, labels=age_labels, right=False)
    dem_val["Age Group"] = pd.cut(
        dem_val["Age"], bins=age_bins, labels=age_labels, right=False
    )

    # Rename the values in the '2020 us presidential election' column to more professional labels
    dem["2020 us presidential election"] = dem["2020 us presidential election"].replace(
        {"I did not vote": "Did Not Vote", "Other candidate": "Other"}
    )
    dem_val["2020 us presidential election"] = dem_val[
        "2020 us presidential election"
    ].replace({"I did not vote": "Did Not Vote", "Other candidate": "Other"})

    # Update the US population data to match the new age groups with "55+"
    us_population_data = {
        "2020 us presidential election": [
            "Joe Biden",
            "Donald Trump",
            "Other",
            "Did Not Vote",
        ],
        "Counts": [81283501, 74223975, 2922155, 93844369],
        "Sex": ["Female", "Male"],
        "Sex Distribution": [168_763_470, 162_685_811],
        "Age Group": ["Under 18", "18-24", "25-34", "35-44", "45-54", "55+"],
        "Age Distribution": [
            73_106_000,
            31_254_763,
            43_408_408,
            33_111_965,
            40_868_806,
            99_231_434,
        ],
    }

    # Create DataFrames for each demographic for the U.S. population
    us_voting_df = pd.DataFrame(
        {
            "Label": us_population_data["2020 us presidential election"],
            "Value": us_population_data["Counts"],
        }
    )
    us_sex_df = pd.DataFrame(
        {
            "Label": us_population_data["Sex"],
            "Value": us_population_data["Sex Distribution"],
        }
    )
    us_age_df = pd.DataFrame(
        {
            "Label": us_population_data["Age Group"],
            "Value": us_population_data["Age Distribution"],
        }
    )

    return dem, dem_val, us_voting_df, us_sex_df, us_age_df


def generate_demographics_plot(
    dem,
    dem_val,
    us_voting_df,
    us_sex_df,
    us_age_df,
    output_path,
    show_plot=False,
):
    # Settings for the pie chart
    columns = ["2020 us presidential election", "Sex", "Age Group"]
    dataframes = [None, dem, dem_val]
    plot_labels = ["US Population", "Generation Sample", "Validation Sample"]
    custom_colors = sns.color_palette("pastel")
    election_colors = [
        custom_colors[0],
        custom_colors[3],
        custom_colors[2],
        custom_colors[1],
    ]
    pastel_colors = sns.color_palette("pastel", 6)

    # Map each age group to a specific color from the pastel palette
    age_group_colors = {
        "Under 18": pastel_colors[0],
        "18-24": pastel_colors[1],
        "25-34": pastel_colors[2],
        "35-44": pastel_colors[3],
        "45-54": pastel_colors[4],
        "55+": pastel_colors[5],
    }

    # Create a 3x3 grid layout
    fig, axes = plt.subplots(3, 3, figsize=(18, 12), subplot_kw=dict(aspect="equal"))

    for i, column in enumerate(columns):
        for j, df in enumerate(dataframes):
            ax = axes[i, j]
            if j == 0:  # Use U.S. population data for the first column
                if column == "2020 us presidential election":
                    data = us_voting_df.set_index("Label")["Value"]
                    colors = election_colors
                elif column == "Sex":
                    data = us_sex_df.set_index("Label")["Value"]
                    colors = sns.color_palette("pastel")
                elif column == "Age Group":
                    data = us_age_df.set_index("Label")["Value"]
                    colors = [age_group_colors[label] for label in data.index]
            else:  # Use generation and validation samples for the other columns
                data = df[column].value_counts()
                if column == "2020 us presidential election":
                    data = data.reindex(
                        ["Joe Biden", "Donald Trump", "Other", "Did Not Vote"]
                    )
                    colors = election_colors
                elif column == "Age Group":
                    data = data.reindex(age_group_colors.keys())
                    colors = [
                        age_group_colors[label]
                        for label in data.index
                        if label in age_group_colors
                    ]
                else:  # For "Sex" column
                    colors = sns.color_palette("pastel")

            # Filter out zero entries before plotting
            data = data[data > 0]

            # Create the pie chart
            ax.pie(
                data,
                labels=data.index,
                autopct="%1.1f%%",
                colors=colors,
                textprops={"fontsize": 14},
                startangle=90,
                counterclock=False,
                wedgeprops={"edgecolor": "white", "linewidth": 3},
            )

            # Add column titles at the top of each column
            if i == 0:
                ax.set_title(plot_labels[j], fontsize=20, pad=30)

    # Add row labels to the side with regular text (not bold) and corrected alignment
    for i, label in enumerate(["2020 Presidential Election", "Gender", "Age Group"]):
        fig.text(
            0.02,
            0.75 - i * 0.3,
            label,
            va="center",
            ha="center",
            rotation=90,
            fontsize=20,
        )

    # Adjust layout and save the plot
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")


def main():
    gen_clean_data_path = os.path.join(
        get_base_dir_path(), "data/survey_data/abortion_generation_20240808_cleaned.csv"
    )
    gen_demographics_data_path = os.path.join(
        get_base_dir_path(),
        "data/private_data/abortion_generation_20240809_demographics_all_no_filter.csv",
    )
    val_demographics_data_path = os.path.join(
        get_base_dir_path(),
        "data/private_data/abortion_validation_20240809_demographics_filtered.csv",
    )
    id_conversion_path = os.path.join(
        get_base_dir_path(), "data/private_data/id_conversion.csv"
    )

    # Load and process the demographics data
    dem, dem_val, us_voting_df, us_sex_df, us_age_df = (
        load_and_process_demographics_data(
            gen_clean_data_path=gen_clean_data_path,
            gen_demographics_data_path=gen_demographics_data_path,
            val_demographics_data_path=val_demographics_data_path,
            id_conversion_path=id_conversion_path,
        )
    )

    # Generate the demographics plot
    generate_demographics_plot(
        dem,
        dem_val,
        us_voting_df,
        us_sex_df,
        us_age_df,
        output_path=get_base_dir_path() / "plots/" / "figure06_demographics.pdf",
    )


if __name__ == "__main__":
    main()
