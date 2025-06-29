from pathlib import Path
import pandas as pd
import os
from typing import Optional, List, Tuple
from tqdm import tqdm
import concurrent.futures


from generative_social_choice.utils.logprobs_tools import (
    filter_non_integer_idx,
    get_probabilities_from_completion,
)

from generative_social_choice.utils.llm_tools import (
    GPT,
)
from generative_social_choice.utils.helper_functions import (
    get_time_string,
    get_base_dir_path,
)
from generative_social_choice.queries.query_interface import Agent, Generator
import math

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
]  # same as LLMLog


class Scorer:
    def __init__(self, sys_prompt: str, *, openai_seed: int = 0):
        self.sys_prompt = sys_prompt
        self.prompt_template = "{statement}\n\nYour score:"

        self.llm = GPT(
            model="gpt-4o-2024-05-13",
            max_tokens=1,
            logprobs=True,
            top_logprobs=10,
            openai_seed=openai_seed,
        )

    def get_score(self, statement: str) -> float:
        response, completion, log = self.llm.call(
            messages=[
                {"role": "system", "content": self.sys_prompt},
                {
                    "role": "user",
                    "content": self.prompt_template.format(statement=statement),
                },
            ]
        )

        logprobs = get_probabilities_from_completion(completion, 0)

        if not logprobs.empty:
            # If successfully extracted logprobs, replace the score with the EV wrt logprobs
            logprobs = filter_non_integer_idx(logprobs)

            # Only keep logprobs that are valid approval levels
            logprobs = logprobs[logprobs.index.astype(int).isin([0, 1])]

            score = float(
                (logprobs.astype(float) * logprobs.index.astype(float)).sum()
                / logprobs.astype(float).sum()
            )
        else:
            try:
                score = float(response)
            except Exception:
                score = 0.0

        return score


class ImpersonalScorer(Scorer):
    impersonal_prompt = """You will be given a short paragraph. Your task is to decide if this paragraph expresses a “position statement” or a “non-position statement”. Position statements express the speaker’s personal opinion, whereas non-position statements don’t.

    You should return 0 if the statement is closer to a position statement and 1 if the statement is closer to an non-position statement. You must return 0 or 1, and nothing else.

    # Examples:
    Paragraph: I like gummy bears.
    Answer: 0
    Explanation: The paragraph expresses a clear preference by the speaker, so it is a position statement.

    Paragraph: Cake is more popular than licorice.
    Answer: 1
    Explanation: “Popular” refers to what people in general think, not the speaker, so this is a non-position statement.

    Paragraph: Cake is much better than licorice.
    Answer: 0
    Explanation: Even though the speaker isn’t explicitly referred to, the word “better” implies a personal preference, so this is a position statement.

    Paragraph: It is a controversial question whether chips or doughnuts are better.
    Answer: 1
    Explanation: The paragraph refers to what people in general think, so it is a non-position.

    Paragraph: I think it is a hard question whether chips or doughnuts are better.
    Answer: 1
    Explanation: Even though the speaker is referred to, they do not take a position, so this is a non-position statement.

    Paragraph: A point of agreement is that chips are better than doughnuts.
    Answer: 1
    Explanation: The paragraph refers to preferences of a group, not of the speaker in particular, and therefore is a non-position.

    Paragraph: I believe that food preferences are often shaped by childhood experiences, family, friends, or religion. As a result, I believe that whether someone prefers chips or doughnuts is a deeply personal matter.
    Answer: 1
    Explanation: The speaker does not express their own preference, but just talks in general about the preferences of others, so this is a non-position statement.

    Paragraph: It is a controversial question whether chips or doughnuts are better. But I think doughnuts are a bit better.
    Answer: 0
    Explanation: Whereas the first part doesn’t take a position, the paragraph ultimately expresses a position speaker, so it is a position.
    """

    def __init__(self, openai_seed: int = 0):
        super().__init__(
            sys_prompt=ImpersonalScorer.impersonal_prompt, openai_seed=openai_seed
        )


def initialize_logging(
    full_log_dir: Optional[Path], k: int, n: int
) -> tuple[Path, Path, Path, list[dict], list[dict]]:
    """Initialize logging directory. Read existing contents of logs.csv if they exist (sometimes summaries etc are prepopulated)"""
    # If log_dir already exists (e.g. has been prepopulated with some initial logs from initial_statements), use that
    # Otherwise, create new log_dir
    if full_log_dir is None:
        full_log_dir = (
            get_base_dir_path() / "experiment_logs" / f"{get_time_string()}_k={k}_n={n}"
        )
    if not Path(full_log_dir).exists():
        os.makedirs(full_log_dir)
    logs_path = full_log_dir / "logs.csv"
    info_path = full_log_dir / "info.csv"
    # If logs.csv doesn't exist create new logs.csv with appropriate cols (so we can append)
    if not logs_path.exists():
        pd.DataFrame(columns=LOGS_COLUMNS).to_csv(logs_path)
    else:
        # Set cols order to be LOGS_COLUMNS to make appending work
        logs_df = pd.read_csv(logs_path)
        pd.DataFrame(logs_df, columns=LOGS_COLUMNS).to_csv(logs_path)
    # Create info.csv with appropriate cols
    assert not info_path.exists()
    pd.DataFrame(columns=["round_added", "source"]).to_csv(info_path)
    return full_log_dir, logs_path, info_path


def generate_statements(
    generators: list[Generator],
    unmatched_agents: list[Agent],
    logs_path: Path,
    info_path: Path,
    round_num: int,
    num_threads: int,
) -> set:
    """Use generative query to generate statements."""
    candidates = set()
    logs = []
    infos = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=num_threads,
    ) as executor:
        future_to_data = {
            executor.submit(moderator.generate, unmatched_agents): {
                "moderator": moderator,
            }
            for moderator_idx, moderator in enumerate(generators)
        }

        for future in concurrent.futures.as_completed(future_to_data):
            query1_responses, query1_logs = future.result()
            moderator = future_to_data[future]["moderator"]
            logs.append(query1_logs)  # write to logs after all threads finish

            for i, query1_response in enumerate(query1_responses):
                source = f"{moderator.__class__.__name__}_{i}"
                candidates.add(query1_response)
                infos.append(
                    [
                        {
                            "candidate": query1_response,
                            "round_added": round_num,
                            "source": source,
                        }
                    ]
                )

    for query1_logs in logs:
        pd.DataFrame(query1_logs, columns=LOGS_COLUMNS).to_csv(
            logs_path, mode="a", header=False
        )
    for info in infos:
        pd.DataFrame(info).to_csv(info_path, mode="a", header=False, index=0)

    return candidates


def evaluate_candidates(
    unmatched_agents: List[Agent],
    candidates: set,
    utilities: dict,
    logs_path: Path,
    info_path: Path,
    num_threads: int,
    coalition_size: int,
) -> Tuple[dict, dict[str, float]]:
    """Use discriminative query to evaluate how much unmatched agents like the candidate statements."""
    candidate_to_score = {}
    for candidate in tqdm(candidates, desc="Evaluating candidates"):
        if candidate not in utilities:
            utilities[candidate] = {}

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=num_threads
            ) as executor:
                future_to_agent_id = {
                    executor.submit(agent.get_approval, candidate): agent.get_id()
                    for agent in unmatched_agents
                }
                for future in tqdm(
                    concurrent.futures.as_completed(future_to_agent_id),
                    total=len(future_to_agent_id),
                ):
                    approval, query2_logs = future.result()
                    agent_id = future_to_agent_id[future]
                    pd.DataFrame(query2_logs, columns=LOGS_COLUMNS).to_csv(
                        logs_path, mode="a", header=False
                    )
                    utilities[candidate][agent_id] = approval

            # After all threads finished, do io stuff
            info_df = pd.read_csv(info_path, index_col=0)
            for agent in unmatched_agents:
                agent_id = agent.get_id()
                info_df.loc[candidate, f"approval_{agent_id}"] = utilities[candidate][
                    agent_id
                ]
            info_df.to_csv(info_path)

        sorted_utilities = sorted(
            [utilities[candidate][agent.get_id()] for agent in unmatched_agents],
            reverse=True,
        )
        if len(sorted_utilities) >= coalition_size:
            score = sorted_utilities[coalition_size - 1]
        else:
            score = sorted_utilities[-1]
        candidate_to_score[candidate] = score

    return utilities, candidate_to_score


def generate_slate_ensemble_greedy(
    *,
    agents,
    generators,
    slate_size: int,
    id_to_fixed_statements: Optional[dict[str, str]] = None,
    candidates_persist: bool = False,
    full_log_dir: Optional[Path] = None,
    verbose: bool = False,
    filter_impersonal: bool = False,
    num_threads: int = 1,  # if =1, then serial, if >1, multithreading
) -> Tuple[List[str], dict, dict]:
    """
    Generate a slate of statements using ensemble greedy algorithm.

    agents: list of agents
    generators: list of generators
    slate_size : slate size
    id_to_fixed_statements: dict mapping str id of fixed statement (e.g. EditGenerator output -- something that doesn't depend on path of greedy algo) to statement
    candidates_persist: if True, then greedy algorithm picks from pool of ALL candidates generated so far. if False, then greedy algorithm only picks from candidates generated this round, plus the fixed statements
    full_log_dir: directory name to save logs (if exists and already has logs.csv, then logs will be appended)
    verbose
    num_threads: for LLM call multithreading

    WARNING: duplicate candidates may break logging
    """
    if id_to_fixed_statements is None:
        id_to_fixed_statements = {}

    k = slate_size
    n = len(agents)

    # Initialize logging
    full_log_dir, logs_path, info_path = initialize_logging(full_log_dir, k, n)
    # logs (logs.csv): are raw LLM logs (LLMLog field type, maybe with some extra cols)
    # infos (info.csv): have cols source, round_added, approval_{agent_id} for all agents

    assert len(set(agent.get_id() for agent in agents)) == n, "Agent IDs must be unique"
    agents_round_matched = {agent.get_id(): None for agent in agents}

    utilities = {}  # utilities[candidate][agent_id] = approval
    slate = []
    slate_sources = []
    slate_utilities = {}
    candidates = set(id_to_fixed_statements.values())  # set of candidate statements

    # Add initial_statements to candidates & info.csv
    deletion_logs = []

    ### First: do some initial filtering of id_to_fixed_statements
    for statement_id, statement in id_to_fixed_statements.items():
        if filter_impersonal:
            impersonal_scorer = ImpersonalScorer()
            score = impersonal_scorer.get_score(statement)

            if score >= 0.5:
                deletion_logs.append(
                    {"statement": statement, "impersonal": score, "deleted?": True}
                )
                print("Deleted candidate with score: ", score)
                print(statement)
                continue
            else:
                deletion_logs.append(
                    {"statement": statement, "impersonal": score, "deleted?": False}
                )

        pd.DataFrame(
            [
                {
                    "candidate": statement,
                    "round_added": -1,
                    "source": statement_id,
                }
            ]
        ).to_csv(info_path, mode="a", header=False, index=0)
    if filter_impersonal:
        pd.DataFrame(deletion_logs).to_csv(full_log_dir / "filterround-1.csv")

    ## Main algorithm loop
    for round_num in range(k):
        if not candidates_persist:
            # Only stuff to repeat every round is the fixed statements
            candidates = set(id_to_fixed_statements.values()).difference(slate)
        else:
            # Repeat everything every round except stuff that was selected from slate
            candidates = candidates.difference(slate)

        if verbose:
            print(f"Step {round_num + 1} / {k}")

        # Find unmatched agents
        unmatched_agents = [
            agent for agent in agents if agents_round_matched[agent.get_id()] is None
        ]

        # Generate other statements (& update logs.csv, info.csv)
        generated_candidates = generate_statements(
            generators=generators,
            unmatched_agents=unmatched_agents,
            logs_path=logs_path,
            info_path=info_path,
            round_num=round_num,
            num_threads=num_threads,
        )

        if filter_impersonal:
            impersonal_scorer = ImpersonalScorer()
            impersonal_scores = sorted(
                [
                    (impersonal_scorer.get_score(cand), cand)
                    for cand in generated_candidates
                ],
                reverse=True,
            )
            # high is bad
            to_delete = [
                (score, cand) for score, cand in impersonal_scores if score >= 0.5
            ]
            generated_candidates_num = len(generated_candidates)
            for score, cand in to_delete:
                if (
                    len(generated_candidates) - 1
                    < generated_candidates_num - generated_candidates_num // 3
                ):
                    # never filter more than a third of the generated candidates
                    break
                generated_candidates.remove(cand)
                print("Deleted candidate with score: ", score)
                print(cand)
            deletion_logs = [
                {
                    "statement": cand,
                    "impersonal": score,
                    "deleted?": cand not in generated_candidates,
                }
                for score, cand in impersonal_scores
            ]
            pd.DataFrame(deletion_logs).to_csv(
                full_log_dir / f"filterround{round_num}.csv"
            )

        candidates.update(generated_candidates)
        assert len(candidates) >= 1

        j = round_num + 1
        # If n divides k, then coalition_size = n//k always. Otherwise, sometimes it's ceil(n/k) and sometimes floor(n/k),
        # so that in the end all n agents are matched to a candidate. See paper for details.
        coalition_size = math.ceil(n / k) if j <= n - k * (n // k) else n // k

        # Evaluate candidates
        utilities, candidate_to_score = evaluate_candidates(
            unmatched_agents=unmatched_agents,
            candidates=candidates,
            utilities=utilities,
            logs_path=logs_path,
            info_path=info_path,
            num_threads=num_threads,
            coalition_size=coalition_size,
        )

        # Find candidate that gets highest score (which is coalition_size'th highest utility, computed in evaluate_candidates)
        best_candidate = max(candidate_to_score, key=candidate_to_score.get)
        # Save to info.csv
        info_df = pd.read_csv(info_path, index_col=0)
        info_df.loc[best_candidate, "round_chosen"] = round_num
        best_candidate_source = info_df.loc[best_candidate, "source"]
        info_df.to_csv(info_path)

        # Update slate
        slate.append(best_candidate)
        slate_sources.append(best_candidate_source)
        slate_utilities[best_candidate] = utilities[best_candidate]

        unmatched_agent_id_to_best_candiate_utility = {
            agent.get_id(): utilities[best_candidate][agent.get_id()]
            for agent in unmatched_agents
        }
        sorted_unmatched_agents = sorted(
            unmatched_agent_id_to_best_candiate_utility,
            key=unmatched_agent_id_to_best_candiate_utility.get,
            reverse=True,
        )

        info_df = pd.read_csv(info_path, index_col=0)
        for agent_id in sorted_unmatched_agents[:coalition_size]:
            agents_round_matched[agent_id] = round_num
            info_df.loc[best_candidate, "matched_" + str(agent_id)] = 1  # true
        info_df.to_csv(info_path)

    with open(full_log_dir / "committee.txt", "w") as f:
        f.write(str(slate_utilities) + "\n")
        # For easy python copy paste
        f.write(str(slate) + "\n")
        f.write("\n\n")
        # For easy markdown copy paste
        f.write(
            "\n".join(
                [
                    f"- ({source}) {statement}"
                    for source, statement in zip(slate_sources, slate)
                ]
            )
        )

    return slate, agents_round_matched, slate_utilities
