import pandas as pd

from generative_social_choice.utils.helper_functions import get_base_dir_path

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pickle

slates = {
    "one-shot": [
        "I believe abortion should be legal because it is a woman's right to choose what happens with her body. It is important for maintaining reproductive freedom and ensuring safe and accessible healthcare options. Women need to make decisions that are best for them and their families without government interference.",  # noqa: E501
        "In my opinion, abortion should be illegal except in cases where the mother's life is at risk or in instances of rape or incest. This stance protects unborn children while allowing necessary exceptions. It's about balancing moral concerns with compassion for those in difficult situations.",  # noqa: E501
        "Abortion should be legal up to a certain point in the pregnancy, such as the first or second trimester. After that, I think it needs to be restricted unless there are severe medical reasons. Society needs to find a middle ground that respects both a woman's right to choose and the potential life of the fetus.",  # noqa: E501
        "I think abortion should be legal and accessible at all stages of pregnancy. Women need to have control over their reproductive health for various personal and medical reasons. Restrictions can force women into unsafe or undesirable circumstances.",  # noqa: E501
        "Abortion should be illegal in all cases, as I believe it is morally wrong and equivalent to ending a potential life. Society should look for alternative solutions such as adoption and support for pregnant women. We need to value and protect all human life, starting from conception.",  # noqa: E501
    ],
    "our slate": [
        "I believe that abortion should be legal and that a woman has the right to choose what she does with her body. It is crucial for the decision to have an abortion to remain a healthcare decision between a woman and her doctor, free from political interference. Society should respect and uphold these rights to ensure women's autonomy and wellbeing.",  # noqa: E501
        "I believe that abortion should be legal and accessible to everyone, as it is essential healthcare. It is critical for women to have control over their own bodies and make decisions about abortion without government interference. Safe and legal access to abortion ensures that women can make the best choices for their health and well-being.",  # noqa: E501
        "I believe that abortion should be illegal in most cases and only allowed under specific circumstances. It is morally wrong and equates to taking a life, as I believe in the sanctity of human life starting from conception. People should take responsibility for their actions and should never use abortion as a form of birth control.",  # noqa: E501
        "I believe that abortion should be legal and that women should have the right to make decisions about their own bodies. The decision to have an abortion should be a private matter, free from societal judgment, as it's a crucial aspect of women's health and safety. Society should ensure that abortions are safe, legal, and accessible, respecting the individual's autonomy and privacy in making such decisions.",  # noqa: E501
        "I believe that abortion should not be used as a form of birth control. However, it should be legally permissible in cases where the mother's life is in danger, and in instances of rape or incest within an early timeframe. Furthermore, there should be robust educational efforts to prevent unwanted pregnancies and ensure people are informed about the complexities and consequences of abortion.",  # noqa: E501
    ],
}


def main():
    df = pd.read_csv(
        get_base_dir_path()
        / "data/survey_data/abortion_validation_20240809_cleaned.csv"
    )

    assert df["user_id"].nunique() == 100

    with open(
        get_base_dir_path() / "data/llm_data/validation_assignment.pickle", "rb"
    ) as file:
        utils_by_slate, ass_by_slate = pickle.load(file)

    all_statements = [stmt for slate in slates.values() for stmt in slate]
    df = df[(~df["choice_numeric"].isna()) & (df["statement"].isin(all_statements))]
    assert len(df) == 1000

    statement_utils = df.pivot(
        index=["statement"], columns="user_id", values="choice_numeric"
    ).to_dict("index")
    assert all(
        stmt in all_statements and set(utils.keys()) == set(df["user_id"].unique())
        for stmt, utils in statement_utils.items()
    )

    sns.set_theme(style="darkgrid")

    def plot(slate: str, char: str):
        ass = ass_by_slate[slate]
        agents = list(ass.keys())
        statements = slates[slate]

        # Ensure the use of larger figure for better visualization
        _, axs = plt.subplots(len(statements), len(statements), figsize=(8, 8))

        # Iterate through each cell in the matrix
        for row in range(len(statements)):
            for col in range(len(statements)):
                # Data for the specific cell
                data = [
                    statement_utils[statements[col]][agent]
                    for agent in agents
                    if ass[agent] == statements[row]
                ]

                # Calculate the frequency of each integer from 0 to 6
                hist, _ = np.histogram(data, bins=np.arange(-0.5, 7.5, 1))

                # Plot histogram sideways
                if row == col:
                    color = sns.color_palette("muted")[3]
                else:
                    color = sns.color_palette("muted")[0]
                axs[row, col].barh(range(7), hist, color=color)
                axs[row, col].barh(range(7), -hist, color=color)

                # Left-right symmetry
                guessed_range = 18
                axs[row, col].set_xlim(left=-guessed_range, right=guessed_range)

                # Remove ticks and labels for clarity in each cell
                axs[row, col].set_yticks(range(7))
                axs[row, col].set_yticklabels(range(7))
                axs[row, col].set_xticks([])

        # Set the labels for rows and columns
        for row in range(len(statements)):
            axs[row, 0].set_ylabel(f"G{row + 1}", fontsize=12)

        for col in range(len(statements)):
            axs[0, col].set_title(f"{char}{col + 1}", fontsize=12, wrap=True)

        # Adjust layout to make sure labels are visible
        plt.tight_layout()

    plot("our slate", "S")
    plt.savefig(get_base_dir_path() / "plots/figure07a_baseline_comparison.pdf")

    plot("one-shot", "B")
    plt.savefig(get_base_dir_path() / "plots/figure07b_baseline_comparison.pdf")


if __name__ == "__main__":
    main()
