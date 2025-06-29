from itertools import product
import json
from generative_social_choice.queries.gen_composite import (
    TagNNGenerator,
)
import pandas as pd
from generative_social_choice.queries.agent_helper_functions import (
    create_agent,
)
import random
from generative_social_choice.utils.helper_functions import (
    get_base_dir_path,
    get_time_string,
)
from tqdm import tqdm
import os
import argparse
from generative_social_choice.queries.query_interface import Generator, Agent
import concurrent.futures


LOG_COLS = [
    "model",
    "params",
    "prompt",
    "system_prompt",
    "messages",
    "response",
    "completion",
    "timestamp",
    "system_fingerprint",
    "json_decode_error",
    "validation_error",
    "response",
    "sampled_agent_ids",
    "clustered_agent_ids",
    "cluster_num",
    "openai_seed",
    "sample_idx",
]

APPROVAL_COLS = [
    "sample_idx",
    "agent_id",
    "generator_idx",
    "generator",
    "approval",
]


def load_agents(
    *,
    dataset: str,
    model: str,
    disc_query_type: str,
    disc_query_prompt_type: str,
    summaries_path: str,
    tags_path: str,
):
    df = pd.read_csv(get_base_dir_path() / dataset)
    df["user_id"] = df["user_id"].astype(str)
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
                prompt_type=disc_query_prompt_type,
            )
        )
    summaries_df = pd.read_csv(summaries_path)
    # Endow agents with summaries
    for agent in agents:
        saved_summary = summaries_df[
            summaries_df["agent_id"].astype(str) == agent.get_id()
        ]["response"].values[0]
        agent.summary = saved_summary

    # Endow agents with tags
    tags_df = pd.read_csv(tags_path)
    subset_df = tags_df.dropna(subset="agent_id")
    for agent in agents:
        agent_tags = subset_df[subset_df["agent_id"].astype(str) == agent.get_id()][
            "response"
        ].values[0]
        # Save agent tags to attr tags
        agent.tags = json.loads(agent_tags)

    return agents


def get_statement_question_text(*, dataset: str):
    statement_question_substring = (
        "Summarize your position on abortion in your own words."
    )
    df = pd.read_csv(get_base_dir_path() / dataset)
    steps_with_substring = df[
        df["question_text"].str.contains(statement_question_substring)
    ]
    if len(steps_with_substring["question_text"].unique()) == 1:
        statement_question_text = (
            steps_with_substring["question_text"].unique()[0].replace("\n", "")
        )
    else:
        raise ValueError(
            "Could not extract the text of the question that asks user to write a statement summarizing their position. This text is needed for all the generators (we use this survey question to tell LLM how to formulate statements.)"
        )
    return statement_question_text


def load_generative_queries(
    *, statement_question_text: str, gen_query_prompt_type: str
):
    """
    Return list of generators to use in the evaluation

    Here we are using all the TagNNGenerators that were used to generate the real slate and also one CoTGenerator
    """

    generators = [
        TagNNGenerator(
            cluster_size=10,
            seed=0,
            prompt_type=gen_query_prompt_type,
            temperature=1,
            statement_question_text=statement_question_text,
        ),
        TagNNGenerator(
            cluster_size=10,
            seed=1,
            prompt_type=gen_query_prompt_type,
            temperature=1,
            statement_question_text=statement_question_text,
        ),
        TagNNGenerator(
            cluster_size=10,
            seed=2,
            prompt_type=gen_query_prompt_type,
            temperature=1,
            statement_question_text=statement_question_text,
        ),
        TagNNGenerator(
            cluster_size=10,
            seed=3,
            prompt_type=gen_query_prompt_type,
            temperature=1,
            statement_question_text=statement_question_text,
        ),
    ]

    return generators


# main function
def run_generative_query_evaluation(
    *,
    generators: list[Generator],
    agents: list[Agent],
    num_samples: int,
    num_agents: int,
    seed: int,
    num_threads_gen: int,
    num_threads_disc: int,
):
    rng = random.Random(seed)  # set seed for how we subsample agents

    # Initialize data structures for logging and storing results
    # Create log dirname
    log_dirname = f"{get_time_string()}__generative_query_eval___{num_samples}__{num_agents}__{len(generators)}"
    log_dir = get_base_dir_path() / "data/llm_data" / log_dirname
    os.makedirs(log_dir)
    log_filename = log_dir / "logs.csv"
    pd.DataFrame(columns=LOG_COLS).to_csv(log_filename, index=False)
    approval_filename = log_dir / "approvals.csv"
    pd.DataFrame(columns=APPROVAL_COLS).to_csv(approval_filename, index=False)

    for sample_idx in tqdm(
        range(num_samples), desc="Running Generative Query Evaluation", unit="sample"
    ):
        # Sample a subset of agents
        sampled_agents = rng.sample(agents, num_agents)

        # Generate statements
        if num_threads_gen == 1:
            generated_statements = {}
            for generator_idx, generator in enumerate(generators):
                print(f"Generator {generator.__class__.__name__}")
                statements, log_list = generator.generate(sampled_agents)
                for log in log_list:
                    log["sample_idx"] = sample_idx
                    log["generator_idx"] = generator_idx
                    log["generator"] = generator.__class__.__name__
                assert (
                    len(statements) == 1
                ), f"expected one statement, got {len(statements)}, statements={statements}"
                generated_statements[generator_idx] = statements[0]
                pd.DataFrame(log_list, columns=LOG_COLS).to_csv(
                    log_filename, mode="a", header=False, index=False
                )
        else:
            generated_statements = {}
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=num_threads_gen
            ) as executor:
                future_to_data = {
                    executor.submit(generator.generate, sampled_agents): {
                        "generator_idx": generator_idx,
                        "generator": generator.__class__.__name__,
                    }
                    for generator_idx, generator in enumerate(generators)
                }

                for future in concurrent.futures.as_completed(future_to_data):
                    data = future_to_data[future]
                    statements, log_list = future.result()
                    for log in log_list:
                        log["sample_idx"] = sample_idx
                        log["generator"] = data["generator"]
                        log["generator_idx"] = data["generator_idx"]
                    assert (
                        len(statements) == 1
                    ), f"expected one statement, got {len(statements)}, statements={statements}"
                    generated_statements[future_to_data[future]["generator_idx"]] = (
                        statements[0]
                    )
                    pd.DataFrame(log_list, columns=LOG_COLS).to_csv(
                        log_filename, mode="a", header=False, index=False
                    )

        # Measure agent utilities
        if num_threads_disc == 1:
            for generator_idx, generator in enumerate(generators):
                for agent in sampled_agents:
                    approval, log_list = agent.get_approval(
                        generated_statements[generator_idx]
                    )
                    for log in log_list:
                        log["sample_idx"] = sample_idx
                    pd.DataFrame(log_list, columns=LOG_COLS).to_csv(
                        log_filename, mode="a", header=False, index=False
                    )
                    pd.DataFrame(
                        [
                            {
                                "sample_idx": sample_idx,
                                "agent_id": agent.get_id(),
                                "generator_idx": generator_idx,
                                "generator": generator.__class__.__name__,
                                "approval": approval,
                            }
                        ],
                        columns=APPROVAL_COLS,
                    ).to_csv(approval_filename, mode="a", header=False, index=False)
        else:
            print("Measuring agent utilities...")
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=num_threads_disc
            ) as executor:
                future_to_data = {
                    executor.submit(agent.get_approval, statement): {
                        "agent_id": agent.get_id(),
                        "statement": statement,
                        "generator_idx": generator_idx,
                        "generator": generators[generator_idx].__class__.__name__,
                    }
                    for (agent, (generator_idx, statement)) in product(
                        sampled_agents, generated_statements.items()
                    )
                }

                for future in concurrent.futures.as_completed(future_to_data):
                    data = future_to_data[future]
                    approval, log_list = future.result()
                    for log in log_list:
                        log["sample_idx"] = sample_idx
                    pd.DataFrame(log_list, columns=LOG_COLS).to_csv(
                        log_filename, mode="a", header=False, index=False
                    )
                    pd.DataFrame(
                        [
                            {
                                "sample_idx": sample_idx,
                                "agent_id": data["agent_id"],
                                "generator_idx": data["generator_idx"],
                                "generator": data["generator"],
                                "approval": approval,
                            }
                        ],
                        columns=APPROVAL_COLS,
                    ).to_csv(approval_filename, mode="a", header=False, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to run the evaluation for",
    )

    parser.add_argument(
        "--num_agents",
        type=int,
        default=80,
        help="Number of agents to sample for each sample",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="data/survey_data/abortion_generation_20240808_cleaned.csv",
        help="Path to the dataset file",
    )

    parser.add_argument(
        "--summaries",
        type=str,
        default="data/llm_data/2024-08-09-11:46:22__summaries__v2norating__abortion_generation_20240808",
        help="Path to directory with summaries",
    )

    parser.add_argument(
        "--tags",
        type=str,
        default="data/llm_data/2024-08-09-15:44:21_generate_tags_abortion_generation_20240808_50",
        help="Path to directory with tags",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-2024-05-13",
        help="Model to use for the agents",
    )

    parser.add_argument(
        "--disc_query_type",
        type=str,
        default="pure_fewshot",
        help="Type of the discriminative query",
    )

    parser.add_argument(
        "--disc_prompt_type",
        type=str,
        default="v2",
        help="Prompt type to use for disc queries",
    )

    parser.add_argument(
        "--gen_query_prompt_type",
        type=str,
        default="v6",
        help="Prompt type to use for gen queries",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--num_threads_gen",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--num_threads_disc",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    # Load agents and generators

    agents = load_agents(
        dataset=args.dataset,
        model=args.model,
        disc_query_type=args.disc_query_type,
        disc_query_prompt_type=args.disc_prompt_type,
        summaries_path=get_base_dir_path() / args.summaries / "logs.csv",
        tags_path=get_base_dir_path() / args.tags / "logs.csv",
    )
    statement_question_text = get_statement_question_text(dataset=args.dataset)
    generators = load_generative_queries(
        statement_question_text=statement_question_text,
        gen_query_prompt_type=args.gen_query_prompt_type,
    )

    # Run the main function
    run_generative_query_evaluation(
        generators=generators,
        agents=agents,
        num_samples=args.num_samples,
        num_agents=args.num_agents,
        seed=args.seed,
        num_threads_gen=args.num_threads_gen,
        num_threads_disc=args.num_threads_disc,
    )
