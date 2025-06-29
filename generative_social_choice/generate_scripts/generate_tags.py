import argparse
import inflect
import pandas as pd
from generative_social_choice.queries.agent_helper_functions import (
    create_agent,
)
from generative_social_choice.queries.prompts.summarize_prompts import get_tag_fields
from generative_social_choice.queries.tagging import compute_tags_of_agent
from generative_social_choice.utils.helper_functions import (
    get_base_dir_path,
    get_time_string,
)
import os
from tqdm import tqdm
import json

import random
import concurrent.futures
import re

inflect_engine = inflect.engine()


def str_to_singleton_list(s):
    if isinstance(s, str):
        return [s]
    else:
        return s


def postprocess_tag(tag: str) -> str:
    # gpt-4o doesn't like ending tags with periods, so removing them
    tag = tag.strip(".")

    # Replace digits with words, because we do logprob parsing by looking at the digits.
    # Example: 'Supports abortion if the fetus is under 2-weeks' -> 'Supports abortion if the fetus is under two-weeks'
    def _replace(match):
        return inflect_engine.number_to_words(match.group())

    return re.sub(r"\d+", _replace, tag)


def extract_summary_prompt_type(summaries: str, topic: str) -> str:
    if "__v2" in summaries:
        return "v2"
    else:
        summary_prompt_type = summaries.removesuffix(f"__{topic}/logs.csv").split("__")[
            -1
        ]
        assert (
            summary_prompt_type[0] == "v" and summary_prompt_type[1].isdigit()
        ), f"Couldn't parse summary prompt type, best attempt was {summary_prompt_type}"


def run(args):
    random.seed(args.seed)  # set global randomness
    model = args.model
    num_agents = args.num_agents
    num_tags = args.num_tags
    prompt_type = args.prompt_type
    num_threads = args.num_threads
    dataset = args.dataset
    summaries = args.summaries
    chunk_size = args.chunk_size
    topic = dataset.removeprefix("data/").removesuffix(".csv").removesuffix("_cleaned")
    summary_prompt_type = extract_summary_prompt_type(summaries=summaries, topic=topic)

    dirname = (
        get_base_dir_path()
        / "experiment_logs"
        / f"{get_time_string()}_generate_tags_{topic}_{num_tags}"
    )
    os.makedirs(dirname)
    log_path = dirname / "logs.csv"
    logs = []

    df = pd.read_csv(get_base_dir_path() / dataset)

    summaries_df = pd.read_csv(get_base_dir_path() / summaries)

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
            prompt_type="v1",  # Filler value, not using disc query anyway
        )
        agents.append(agent)

    # Endow agents with summaries
    for agent in agents:
        saved_summary = summaries_df[summaries_df["agent_id"] == agent.get_id()][
            "response"
        ].values[0]
        agent.summary = saved_summary

    # Subsample agents
    if num_agents:
        agents = random.sample(agents, num_agents)

    # Get tags
    tags = []
    for agent in agents:
        summary = json.loads(agent.summary)
        for tag in get_tag_fields(prompt_type=summary_prompt_type):
            tags.extend(str_to_singleton_list(summary[tag]))

    print(f"Subsampling {num_tags} tags from {len(tags)} tags")
    tags = random.sample(list(set(tags)), num_tags)

    # Postprocesses tags
    tags = [postprocess_tag(tag) for tag in tags]

    # For each agent, get values for tags
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_data = {
            executor.submit(
                compute_tags_of_agent,
                agent=agent,
                fields=tags,
                prompt_type=prompt_type,
                chunk_size=chunk_size,
            ): {"agent_id": agent.get_id()}
            for agent in agents
        }
        for future in tqdm(
            concurrent.futures.as_completed(future_to_data), total=len(future_to_data)
        ):
            response, log_list = future.result()
            logs.append(
                {
                    "response": response,
                    "agent_id": str(future_to_data[future]["agent_id"]),
                }
            )
            logs.extend(log_list)
            pd.DataFrame(logs).to_csv(log_path, index=False)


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
        "--summaries",
        type=str,
        default="data/llm_data/2024-08-09-11:46:22__summaries__v2norating__abortion_generation_20240808/logs.csv",
    )

    parser.add_argument("--model", type=str, default="gpt-4o-2024-05-13")

    parser.add_argument(
        "--num_tags",
        type=int,
        default=50,
        help="How many tags to subsample.",
    )

    parser.add_argument(
        "--num_agents",
        type=int,
        default=None,
        help="If None, do all possible agents. Else, subsample",
    )

    parser.add_argument(
        "--prompt_type",
        type=str,
        default="v1",
    )

    parser.add_argument(
        "--num_threads",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--chunk_size",
        type=int,
        default=50,
        help="How many tags to give the LLM to label at once. If >100, LLM hallucinates extra fields",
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
