import argparse
from ast import literal_eval

import pandas as pd
from generative_social_choice.queries.agent_helper_functions import (
    create_agent,
)
from generative_social_choice.utils.helper_functions import (
    get_base_dir_path,
    get_time_string,
)
import os
from tqdm import tqdm

import random
import concurrent.futures


def run(args):
    random.seed(args.seed)  # set global randomness
    model = args.model
    num_samples = args.num_samples
    prompt_type = args.prompt_type
    ignore_rating_questions = args.ignore_rating_questions
    num_threads = args.num_threads
    dataset = args.dataset
    topic = dataset.removeprefix("data/").removesuffix(".csv").removesuffix("_cleaned")

    dirname = (
        get_base_dir_path()
        / "data/llm_data/"
        / f"{get_time_string()}__summaries__{prompt_type}{'norating' if ignore_rating_questions else ''}__{topic}"
    )
    os.makedirs(dirname)
    log_path = dirname / "logs.csv"
    logs = []

    df = pd.read_csv(get_base_dir_path() / dataset)
    if ignore_rating_questions:
        approval_choices = df[~df["json_choices"].isna()]["json_choices"].iloc[-1]
        approval_levels = {
            choice: i for i, choice in enumerate(literal_eval(approval_choices))
        }

        df = df[df["question_type"] == "QuestionTypeIdentifier.LONGTEXT"]
        assert (
            len(df) > 0
        ), "No questions of question_type QuestionTypeIdentifier.LONGTEXT in dataset. Maybe ‘question_type’ follows a different convention?"
    else:
        approval_levels = None

    # Get agents
    agents = []
    for id in df["user_id"].unique():
        user_df = df[df["user_id"] == id][
            [
                "question_text",
                "statement",
                "json_choices",
                "choice_numeric",
                "choice",
                "text",
            ]
        ].reset_index(drop=True)
        agent = create_agent(
            id=id,
            user_data=user_df,
            model=model,
            disc_query_type="pure_fewshot",  # Filler value, not using disc query anyway
            prompt_type="v2",  # Filler value, not using disc query anyway
            approval_levels=approval_levels,
        )
        agents.append(agent)

    if num_samples:
        agents = random.sample(agents, num_samples)

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_data = {
            executor.submit(
                agent.generate_summary, overwrite=True, prompt_type=prompt_type
            ): {"agent_id": agent.get_id()}
            for agent in agents
        }
        for future in tqdm(
            concurrent.futures.as_completed(future_to_data), total=len(future_to_data)
        ):
            _, log = future.result()
            log[0]["agent_id"] = str(future_to_data[future]["agent_id"])
            logs.extend(log)
            pd.DataFrame(logs).to_csv(log_path, index=False)

    print(f"{len(agents)} summaries saved to {log_path}")


def parse_args():
    # Use argparse to parse args for dataset_path, holdout (store if true)

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        default="data/survey_data/abortion_generation_20240808_cleaned.csv",
        help="Path to dataset to use. Must have cols user_id, question_text, statement, json_choices, choice, choice_numeric, text. If setting --ignore_rating_questions, must also have column question_type.",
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
        help="Default is v2 because it removes useless fields in v1",
    )

    parser.add_argument(
        "--ignore_rating_questions",
        action="store_true",
        help="Hide the rating questions from the summarization prompt.",
    )

    parser.add_argument(
        "--num_threads",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = parse_args()

    run(args)
