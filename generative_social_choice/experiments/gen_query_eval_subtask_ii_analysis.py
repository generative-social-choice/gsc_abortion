import pandas as pd
from generative_social_choice.utils.helper_functions import get_base_dir_path
from scipy.stats import beta


def main():
    loc = "data/llm_data"
    dirname = "2024-09-21-01:01:09__bakker__abortion_generation_20240808__1000__4__5__pure_fewshot__v6+v6+v6+v6+v6__v2__gpt-4o-2024-05-13__0"

    approvals_df = pd.read_csv(
        get_base_dir_path() / f"{loc}/{dirname}/approvals.csv", keep_default_na=False
    )
    # approvals_df = approvals_df[approvals_df["statement_source"] != "self"]
    approvals_df["statement_source"] = approvals_df["statement_source"].replace(
        "self", "human"
    )
    print(approvals_df["statement_source"].unique())

    approvals_df["statement_id"] = approvals_df["statement_id"].map(
        lambda x: x.removesuffix("_0")
    )

    # because some statements might not be generated, number the LLM statements for a given sample from 1 counting upwards
    def assign_statement_index(group):
        return group.rank(method="dense", ascending=True).astype(int)

    approvals_df["llm_rank"] = -1
    approvals_df.loc[(approvals_df["statement_source"] == "llm"), "llm_rank"] = (
        approvals_df[(approvals_df["statement_source"] == "llm")]
        .groupby("sample_idx")["statement_id"]
        .transform(assign_statement_index)
    )
    approvals_df["statement_source_reranked"] = approvals_df["statement_source"]
    approvals_df.loc[
        (approvals_df["statement_source"] == "llm"), "statement_source_reranked"
    ] = "llm" + approvals_df.loc[
        approvals_df["statement_source"] == "llm", "llm_rank"
    ].astype(str)

    plot_df = (
        approvals_df.groupby(
            [
                "sample_idx",
                "statement_source",
                "statement_source_reranked",
                "statement_id",
                "statement",
                "llm_rank",
            ]
        )
        .agg({"approval": "min"})
        .reset_index()
        .rename(columns={"approval": "min_approval"})
    )

    # TODO: could do this to only consider data points where all generations succeeded. But, instead, we’ll just pretend those statements don’t exist. Whenever we take the max, this is conservative because there are fewer LLM statements to take the max over
    plot_df["num_statements"] = plot_df.groupby(["sample_idx"])["llm_rank"].transform(
        "nunique"
    )
    # plot_df = plot_df[plot_df["num_statements"] == 9]

    best_human_statements = (
        plot_df[plot_df["statement_source"] == "human"]
        .groupby("sample_idx", group_keys=False)
        .apply(lambda x: x.loc[x["min_approval"].idxmax()])
    )
    best_human_statements["statement_source"] = "best_human"
    best_human_statements["statement_source_reranked"] = "best_human"

    nonhuman_statements = plot_df[plot_df["statement_source"] != "human"]
    nonhuman_statements["statement_source"] = nonhuman_statements["statement_id"]
    best_df = pd.concat([nonhuman_statements, best_human_statements]).sort_values(
        by=["sample_idx", "statement_source"]
    )
    diff_df = nonhuman_statements.join(
        best_human_statements[["sample_idx", "min_approval"]],
        on="sample_idx",
        rsuffix="_best_human",
    )
    diff_df["min_approval_diff_best_human"] = (
        diff_df["min_approval"] - diff_df["min_approval_best_human"]
    )

    pivot_best_df = best_df.pivot(
        index="sample_idx", columns="statement_source_reranked", values="min_approval"
    )

    for i in range(1, 6):
        pivot_best_df[f"best of {i}"] = pivot_best_df[
            [f"llm{j+1}" for j in range(i)]
        ].max(axis=1)

    data = []
    for col in pivot_best_df.columns:
        win_against_human = pivot_best_df.apply(
            lambda x: (
                1
                if x[col] > x["best_human"]
                else 0.5
                if x[col] == x["best_human"]
                else 0
            ),
            axis=1,
        )  # in particular, nan counts as a loss
        data.append(
            {
                "generator": col,
                "win rate against best human": win_against_human.mean().round(3),
                "win rate 95%": (
                    beta.ppf(
                        0.025,
                        0.5 + win_against_human.sum(),
                        0.5 + (1 - win_against_human).sum(),
                    ).round(3),
                    beta.ppf(
                        0.975,
                        0.5 + win_against_human.sum(),
                        0.5 + (1 - win_against_human).sum(),
                    ).round(3),
                ),
                "mean min rating": pivot_best_df[col].mean().round(3),
            }
        )
    df_stats = pd.DataFrame(data)
    df_stats.sort_values(by=["win rate against best human"], inplace=True)

    print(df_stats[df_stats["generator"].str.contains("best of")].to_markdown())


if __name__ == "__main__":
    main()
