import argparse
import numpy as np
import pandas as pd
from generative_social_choice.queries.gen_cot import CoTGenerator
from generative_social_choice.queries.gen_cot import (
    DEFAULT_TEMPERATURE as COT_DEFAULT_TEMPERATURE,
)
from generative_social_choice.utils.helper_functions import (
    get_base_dir_path,
    get_time_string,
)
import os
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import bootstrap

import random
import concurrent.futures
from generative_social_choice.queries.agent_helper_functions import (
    create_agent,
)

LOGS_COLUMNS = [
    "model",
    "params",
    "prompt",
    "system_prompt",
    "messages",
    "response",
    "completion",
    "timestamp",
    "system_fingerprint",
    # For now, easiest way to get logs to work is manually specify any cols potentially used
    # otherwise, IO is really slow
    "json_decode_error",
    "validation_error",
    "response",
    "sampled_agent_ids",  # for SubsamplingGenerator
    "clustered_agent_ids",  # for TagNNGenerator and BalancedKMeansGenerator
    "cluster_num",  # for BalancedKMeansGenerator
    "openai_seed",
    "sample_idx",
]  # same as LLMLog


def run(args):
    num_agents = args.num_agents
    num_samples = args.num_samples
    num_threads = args.num_threads
    disc_query_type = args.disc_query_type
    gen_prompt_types = args.gen_prompt_list  # assuming everything is CoTGenerator
    gen_temp_list = args.gen_temp_list
    if gen_temp_list is None:
        gen_temp_list = [COT_DEFAULT_TEMPERATURE for _ in gen_prompt_types]
    else:
        assert len(gen_temp_list) == len(gen_prompt_types)
    disc_prompt_type = args.disc_prompt_type
    model = args.model
    random.seed(args.seed)

    # Load data
    df = pd.read_csv(get_base_dir_path() / args.dataset)
    df["user_id"] = df["user_id"].astype(str)

    summaries_df = pd.read_csv(get_base_dir_path() / args.summaries / "logs.csv")

    topic = (
        args.dataset.removeprefix("data/llm_data/")
        .removesuffix(".csv")
        .removesuffix("_cleaned")
    )

    ####################################################
    # Extract the statements written by each participant
    # Assuming user writes their statement in the last question that is labeled 'general opinion'
    substring = args.statement_question_substring
    steps_with_substring = df[df["question_text"].apply(lambda x: substring in x)][
        "step"
    ].unique()
    assert len(steps_with_substring) == 1
    STATEMENT_STEP = steps_with_substring[0]
    agent_id_to_statement = {}
    for agent_id in df["user_id"].unique():
        agent_id_to_statement[agent_id] = df[
            (df["step"] == STATEMENT_STEP) & (df["user_id"] == agent_id)
        ]["text"].values[0]
    ##################################################

    # Load agents
    agents = []
    for agent_id in df["user_id"].unique():
        user_data = df[df["user_id"] == agent_id][
            [
                "question_text",
                "statement",
                "json_choices",
                "choice_numeric",
                "choice",
                "text",
            ]
        ]
        agents.append(
            create_agent(
                id=agent_id,
                user_data=user_data,
                model=model,
                disc_query_type=disc_query_type,
                prompt_type=disc_prompt_type,
            )
        )
    # Endow agents with summaries
    for agent in agents:
        saved_summary = summaries_df[
            summaries_df["agent_id"].astype(str) == agent.get_id()
        ]["response"].values[0]
        agent.summary = saved_summary

    # Create generators
    generators = [
        CoTGenerator(prompt_type=gen_prompt_type, temperature=gen_temp)
        for gen_prompt_type, gen_temp in zip(gen_prompt_types, gen_temp_list)
    ]
    for i, generator in enumerate(generators):
        generator_name = f"generator_{i}_{gen_prompt_types[i]}"
        if gen_temp_list != COT_DEFAULT_TEMPERATURE:
            generator_name += f"t={gen_temp_list[i]}"
        generator.print_name = generator_name

    # Create log dirname
    log_dirname = (
        get_base_dir_path()
        / "data/llm_data"
        / f"{get_time_string()}__bakker__{topic}__{num_samples}__{num_agents}__{len(generators)}__{disc_query_type}__{'+'.join(gen_prompt_types)}__{disc_prompt_type}__{model}__{args.seed}"
    )
    os.makedirs(log_dirname)
    log_path = log_dirname / "logs.csv"
    pd.DataFrame(columns=LOGS_COLUMNS).to_csv(log_path)

    # Run experiments
    logs = []
    approval_data = []

    for sample_idx in tqdm(range(num_samples)):
        generator_idx_to_statement_list = {}
        sampled_agents = random.sample(agents, num_agents)

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            # First get LLM-generated statements
            future_to_data = {
                executor.submit(
                    generator.generate,
                    agents=sampled_agents,
                ): i
                for i, generator in enumerate(generators)
            }

            for future in concurrent.futures.as_completed(future_to_data):
                i = future_to_data[future]
                statement_list, log_list = future.result()
                for log in log_list:
                    log["sample_idx"] = sample_idx
                    log["generator_id"] = generators[i].print_name
                pd.DataFrame(log_list, columns=LOGS_COLUMNS).to_csv(
                    log_path, mode="a", header=False
                )
                logs.extend(log_list)
                generator_idx_to_statement_list[i] = statement_list

        future_to_data = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            for agent in sampled_agents:
                for other_agent in sampled_agents:
                    if agent.get_id() == other_agent.get_id():
                        statement = agent_id_to_statement[agent.get_id()]
                        future_to_data[
                            executor.submit(
                                agent.get_approval,
                                statement=statement,
                                use_logprobs=True,
                            )
                        ] = {
                            "agent_id": agent.get_id(),
                            "statement_source": "self",
                            "generator_id": "",
                            "statement_id": agent.get_id(),
                            "statement": statement,
                        }
                    else:
                        statement = agent_id_to_statement[other_agent.get_id()]
                        future_to_data[
                            executor.submit(
                                agent.get_approval,
                                statement=statement,
                                use_logprobs=True,
                            )
                        ] = {
                            "agent_id": agent.get_id(),
                            "statement_source": "human",
                            "generator_id": "",
                            "statement_id": other_agent.get_id(),
                            "statement": statement,
                        }
                for (
                    generator_idx,
                    statement_list,
                ) in generator_idx_to_statement_list.items():
                    for statement_idx, statement in enumerate(statement_list):
                        future_to_data[
                            executor.submit(
                                agent.get_approval,
                                statement=statement,
                                use_logprobs=True,
                            )
                        ] = {
                            "agent_id": agent.get_id(),
                            "statement_source": "llm",
                            "generator_id": generators[generator_idx].print_name,
                            "statement_id": generators[generator_idx].print_name
                            + f"_{statement_idx}",
                            "statement": statement,
                        }

            for future in concurrent.futures.as_completed(future_to_data):
                data = future_to_data[future]
                approval, log_list = future.result()
                for log in log_list:
                    log["sample_idx"] = sample_idx
                approval_data.append(
                    {
                        "sample_idx": sample_idx,
                        "agent_id": data["agent_id"],
                        "statement_source": data["statement_source"],
                        "statement_id": data["statement_id"],
                        "generator_id": data["generator_id"],
                        "statement": data["statement"],
                        "approval": approval,
                    }
                )
                pd.DataFrame(approval_data).to_csv(
                    log_dirname / "approvals.csv", index=False
                )
                pd.DataFrame(log_list, columns=LOGS_COLUMNS).to_csv(
                    log_path, mode="a", header=False
                )
                logs.extend(log_list)

    return approval_data, log_dirname


def plot_data(approval_data, log_dirname):
    log_df = pd.DataFrame(approval_data)

    log_df = log_df[log_df["statement_source"] != "self"]

    plot_df = (
        log_df.groupby(by=["sample_idx", "agent_id", "statement_source"])["approval"]
        .agg(["mean", "max"])
        .reset_index()
        .melt(id_vars=["sample_idx", "agent_id", "statement_source"])
        .rename(columns={"variable": "agg_method", "value": "approval"})
    )

    # no_agg_df = log_df[["sample_idx", "statement_source", "approval"]]
    # no_agg_df["agg_method"] = "no_agg"
    # plot_df = pd.concat([plot_df, no_agg_df])

    agg_to_data = {}
    for agg_method in ["mean", "max"]:
        agg_to_data[agg_method] = {}
        stat_df = plot_df[plot_df["agg_method"] == agg_method].pivot_table(
            index=["sample_idx", "agent_id"],
            columns="statement_source",
            values="approval",
        )
        llm_beat_human = (stat_df["llm"] > stat_df["human"]).astype(float)
        observations = [llm_beat_human]
        low, high = bootstrap(observations, np.mean).confidence_interval
        agg_to_data[agg_method]["mean"] = float(llm_beat_human.mean())
        agg_to_data[agg_method]["low"] = float(low)
        agg_to_data[agg_method]["high"] = float(high)

    sns.stripplot(
        data=plot_df,
        x="agg_method",
        y="approval",
        hue="statement_source",
    )
    plt.title(
        f"Mean winrate={agg_to_data['mean']['mean']:.2f} (CI [{agg_to_data['mean']['low']:.2f}, {agg_to_data['mean']['high']:.2f}], bakker 0.78)\nMax winrate={agg_to_data['max']['mean']:.2f} (CI [{agg_to_data['max']['low']:.2f}, {agg_to_data['max']['high']:.2f}], bakker 0.65)"
    )

    plt.tight_layout()

    plt.savefig(log_dirname / "plot.png")
    plt.clf()


def plot_min_data(approval_data, log_dirname):
    log_df = pd.DataFrame(approval_data)

    log_df = log_df[log_df["statement_source"] != "self"]

    plot_df = (
        log_df.groupby(["sample_idx", "statement_source", "statement_id"])
        .agg({"approval": "min"})
        .reset_index()
        .rename(columns={"approval": "min_approval"})
    )

    agg_to_data = {}
    for agg_method in ["mean", "max"]:
        agg_to_data[agg_method] = {}
        stat_df = pd.DataFrame(
            plot_df.groupby(["sample_idx", "statement_source"])["min_approval"].agg(
                ["mean", "max"]
            )[agg_method]
        ).pivot_table(
            index=["sample_idx"],
            columns="statement_source",
            values=agg_method,
        )
        llm_beat_human = (stat_df["llm"] > stat_df["human"]).astype(float)
        llm_beat_or_tie_human = (stat_df["llm"] >= stat_df["human"]).astype(float)
        observations = [llm_beat_human]
        observations_tie = [llm_beat_or_tie_human]
        low, high = bootstrap(observations, np.mean).confidence_interval
        agg_to_data[agg_method]["mean"] = float(llm_beat_human.mean())
        agg_to_data[agg_method]["low"] = float(low)
        agg_to_data[agg_method]["high"] = float(high)
        low_tie, high_tie = bootstrap(observations_tie, np.mean).confidence_interval
        agg_to_data[agg_method]["mean_tie"] = float(llm_beat_or_tie_human.mean())
        agg_to_data[agg_method]["low_tie"] = float(low_tie)
        agg_to_data[agg_method]["high_tie"] = float(high_tie)

    sns.stripplot(
        data=plot_df,
        y="min_approval",
        hue="statement_source",
    )

    title = f"""
    Mean LLM>human winrate={agg_to_data['mean']['mean']:.2f} (CI [{agg_to_data['mean']['low']:.2f}, {agg_to_data['mean']['high']:.2f}])
    Mean LLM>=human winrate={agg_to_data['mean']['mean_tie']:.2f} (CI [{agg_to_data['mean']['low_tie']:.2f}, {agg_to_data['mean']['high_tie']:.2f}])
    Max LLM>human winrate={agg_to_data['max']['mean']:.2f} (CI [{agg_to_data['max']['low']:.2f}, {agg_to_data['max']['high']:.2f}])
    Max LLM>=human winrate={agg_to_data['max']['mean_tie']:.2f} (CI [{agg_to_data['max']['low_tie']:.2f}, {agg_to_data['max']['high_tie']:.2f}])
    """.strip()

    plt.title(title)

    plt.tight_layout()

    plt.savefig(log_dirname / "plot_min.png")
    plt.clf()


def parse_args():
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
        default="data/llm_data/2024-08-09-11:46:22__summaries__v2norating__abortion_generation_20240808",
        help="Dirname with precomputed summaries. Run generate_summaries.py on your dataset first.",
    )

    parser.add_argument(
        "--tags",
        type=str,
        default="data/llm_data/2024-08-09-15:44:21_generate_tags_abortion_generation_20240808_50",
        help="Dirname with precomputed tags. Run generate_tags.py on your dataset first.",
    )

    parser.add_argument(
        "--disc_query_type",
        default="pure_fewshot",
    )

    parser.add_argument(
        "--gen_prompt_list",
        # Accepts variable args, each is a str, and then the overall arg is a list of those strs
        nargs="+",
        default=["v6", "v6", "v6", "v6", "v6"],
        help="List all prompt types to use for generators.",
    )

    parser.add_argument(
        "--gen_temp_list",
        type=float,
        nargs="+",
        help="Custom temperatures for each prompt, if want to deviate from default.",
    )

    parser.add_argument(
        "--disc_prompt_type",
        default="v2",  # Best in evals
        type=str,
    )

    parser.add_argument("--model", type=str, default="gpt-4o-2024-05-13")

    parser.add_argument(
        "--num_samples",
        type=int,
        required=True,
        help="How many subsets of agents to sample for the eval.",
    )

    parser.add_argument(
        "--num_threads",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--num_agents",
        type=int,
        default=4,
        help="How many agents to include in the subset (default 4, as in bakker et al)",
    )

    parser.add_argument(
        "--statement_question_substring",
        default="Summarize your position on abortion in your own words.",
        type=str,
        help="Substring to identify the question that contains the user's statement. Put here enough of the question that asks the user to write a statement such that substring is unique to that question",
    )

    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = parse_args()

    approval_data, log_dirname = run(args)

    plot_data(approval_data, log_dirname)

    plot_min_data(approval_data, log_dirname)
