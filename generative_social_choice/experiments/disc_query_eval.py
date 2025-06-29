import argparse
import itertools
import pandas as pd
from generative_social_choice.utils.helper_functions import (
    get_base_dir_path,
    get_time_string,
)
import os
from tqdm import tqdm
import json
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Optional


import random
import concurrent.futures
from generative_social_choice.queries.agent_helper_functions import (
    create_agent,
    get_score_col,
)


from generative_social_choice.queries.agent_helper_functions import (
    prompt_type_compatible_with_logprobs,
)


def compute_pair_acc(logs_df: pd.DataFrame) -> Optional[float]:
    total_pair_correct = 0
    total_pair = 0

    for i1, i2 in itertools.combinations(logs_df.index, 2):
        correct_choice1 = logs_df.loc[i1, "correct_choice"]
        correct_choice2 = logs_df.loc[i2, "correct_choice"]
        choice1 = round(logs_df.loc[i1, "choice"], 2)
        choice2 = round(logs_df.loc[i2, "choice"], 2)
        if correct_choice2 > correct_choice1:
            if choice2 > choice1:
                total_pair_correct += 1
            total_pair += 1
        elif correct_choice1 > correct_choice2:
            if choice1 > choice2:
                total_pair_correct += 1
            total_pair += 1
        # Otherwise, if equal, skip
    return total_pair_correct / total_pair if total_pair > 0 else None


def run(args):
    random.seed(args.seed)  # set global randomness
    use_logprobs = args.use_logprobs
    model = args.model
    disc_query_type = args.disc_query_type
    num_samples = args.num_samples
    prompt_type = args.prompt_type
    score_col = get_score_col(prompt_type, disc_query_type)
    num_threads = args.num_threads
    dataset = args.dataset
    topic = dataset.removeprefix("data/").removesuffix(".csv").removesuffix("_cleaned")
    topic

    if use_logprobs:
        assert prompt_type_compatible_with_logprobs(disc_query_type, prompt_type)

    dirname = (
        get_base_dir_path()
        / "data/llm_data"
        / f"{get_time_string()}_validate_queries_{disc_query_type}_{topic}"
    )
    os.makedirs(dirname)
    log_filename = dirname / "logs.csv"

    df = pd.read_csv(get_base_dir_path() / dataset)
    statements = df["statement"].dropna().unique()

    print("Assembling queries to make...")
    agent_heldout_q_correct_choice_tuples = []
    for id in df["user_id"].unique():
        for statement in statements:
            user_df = df[df["user_id"] == id][
                [
                    "question_text",
                    "statement",
                    "json_choices",
                    "choice_numeric",
                    "choice",
                    "text",
                    "question_type",
                ]
            ].reset_index(drop=True)
            user_df = user_df.drop(columns=["question_type"])
            correct_choice = float(
                user_df[user_df.loc[:, "statement"] == statement]
                .loc[:, "choice_numeric"]
                .values[0]
            )
            assert not pd.isna(correct_choice)
            heldout_df = user_df[user_df.loc[:, "statement"] != statement]
            agent = create_agent(
                id=id,
                user_data=heldout_df,
                model=model,
                disc_query_type=disc_query_type,
                prompt_type=prompt_type,
            )
            agent_heldout_q_correct_choice_tuples.append(
                (agent, statement, correct_choice)
            )

    logs = []

    if num_samples and len(agent_heldout_q_correct_choice_tuples) > num_samples:
        agent_heldout_q_correct_choice_tuples = random.sample(
            agent_heldout_q_correct_choice_tuples, num_samples
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_data = {
            executor.submit(agent.get_approval, statement, use_logprobs): {
                "correct_choice": correct_choice,
                "agent_id": agent.get_id(),
                "statement": statement,
            }
            for agent, statement, correct_choice in agent_heldout_q_correct_choice_tuples
        }
        for future in tqdm(
            concurrent.futures.as_completed(future_to_data),
            total=len(future_to_data),
        ):
            # usually wrap future.result() in try-except, but leaving raw for debugging
            choice, log = future.result()
            log[0]["correct_choice"] = future_to_data[future]["correct_choice"]
            log[0]["agent_id"] = future_to_data[future]["agent_id"]
            log[0]["statement"] = future_to_data[future]["statement"]
            # doing this, rather than choice, in case using logprobs
            log[0]["choice"] = json.loads(log[0]["response"])[score_col]
            if use_logprobs:
                log[0]["full_dist"] = json.loads(log[0]["response"])["full_dist"]
            logs.extend(log)
            pd.DataFrame(logs).to_csv(log_filename, index=False)

    # Plot heatmap

    logs_df = pd.DataFrame(logs)

    pair_acc = compute_pair_acc(logs_df)
    print(f"Pairwise accuracy: {pair_acc}")

    mad = round(float(abs(logs_df["correct_choice"] - logs_df["choice"]).mean()), 2)
    print(f"Mean absolute difference: {mad}")

    plot_df = (
        logs_df[["choice", "correct_choice"]].apply(lambda x: round(x)).astype(int)
    )

    title = f"{args.dataset}\nMAD={mad}, pair_acc={pair_acc}, disc_query_type={disc_query_type}, prompt_type={prompt_type}"

    sns.heatmap(
        plot_df.pivot_table(index="correct_choice", columns="choice", aggfunc=len),
        annot=True,
        cmap="Blues",
    )
    plt.title(title)
    plt.savefig(dirname / "heatmap.png", bbox_inches="tight")


def parse_args():
    # Use argparse to parse args for dataset_path, holdout (store if true)

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        default="data/survey_data/abortion_generation_20240808_cleaned.csv",
        help="Path to dataset to use. Must have cols user_id, question_text, statement, json_choices, choice, choice_numeric, text.",
    )

    parser.add_argument(
        "--disc_query_type",
        default="pure_fewshot",
    )

    parser.add_argument("--model", type=str, default="gpt-4o-2024-05-13")

    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="If None, do all possible queries. Else, subsample",
    )

    parser.add_argument(
        "--prompt_type",
        type=str,
        default="v2",
    )

    parser.add_argument(
        "--use_logprobs",
        action="store_true",
        help="If enabled, replace LLM's completed score with EV taken over logprobs.",
    )

    parser.add_argument(
        "--num_threads",
        type=int,
        default=1,
    )

    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = parse_args()

    run(args)
