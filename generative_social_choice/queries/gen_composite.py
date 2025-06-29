from typing import List, Tuple
from MinSizeKmeans.minsize_kmeans.minmax_kmeans import (
    minsize_kmeans,
)
from generative_social_choice.queries.gen_cot import (
    DEFAULT_STATEMENT_QUESTION_TEXT,
    CoTGenerator,
)
from random import Random

from generative_social_choice.queries.query_interface import Agent
from generative_social_choice.utils.llm_tools import LLMLog
import pandas as pd
from scipy.spatial.distance import cdist
import concurrent.futures


class SubsamplingCoTGenerator(CoTGenerator):
    def __init__(
        self,
        *,
        sample_size: int,
        openai_seed: int = 0,
        seed: int = 0,
        prompt_type: str = "v6",
        statement_question_text: str = DEFAULT_STATEMENT_QUESTION_TEXT,
        temperature: float = 0,
    ):
        super().__init__(
            prompt_type=prompt_type,
            openai_seed=openai_seed,
            statement_question_text=statement_question_text,
            temperature=temperature,
        )
        self.sample_size = sample_size
        self.seed = seed  # not the openai seed, other sources of randomness
        self.random = Random(seed)

    def generate(
        self,
        agents: List[Agent],
    ) -> Tuple[List[str], List[LLMLog]]:
        if len(agents) > self.sample_size:
            sampled_agents = self.random.sample(agents, self.sample_size)
        else:
            sampled_agents = agents
        statement_list, log_list = super().generate(sampled_agents)
        log_list[-1]["sampled_agent_ids"] = [agent.get_id() for agent in sampled_agents]
        return statement_list, log_list


class TagNNGenerator(CoTGenerator):
    """
    Pick random agent. Find nearest neighbors in tag space. Generate statement.
    """

    def __init__(
        self,
        *,
        cluster_size: int,
        openai_seed: int = 0,
        seed: int = 0,
        prompt_type: str = "v6",
        statement_question_text: str = DEFAULT_STATEMENT_QUESTION_TEXT,
        temperature: float = 0,
    ):
        super().__init__(
            prompt_type=prompt_type,
            openai_seed=openai_seed,
            statement_question_text=statement_question_text,
            temperature=temperature,
        )
        self.cluster_size = cluster_size
        self.seed = seed  # not the openai seed, other sources of randomness
        self.random = Random(seed)

    def generate(
        self,
        agents: List[Agent],
    ) -> Tuple[str, List[LLMLog]]:
        for agent in agents:
            assert hasattr(agent, "tags"), "agent.tag must contain dict of tags"
        ## Build df of tag data

        data = [{"agent_id": agent.get_id(), **agent.tags} for agent in agents]
        df = pd.DataFrame(data)
        agent_idx = self.random.randint(0, len(agents) - 1)
        agent_v = df.drop("agent_id", axis=1).iloc[agent_idx].values
        distances = cdist(
            agent_v.reshape(1, -1),
            df.drop("agent_id", axis=1).values,
            metric="euclidean",
        )
        df["distance"] = distances[0]
        agent_ids = (
            df.sort_values("distance").head(self.cluster_size)["agent_id"].tolist()
        )
        clustered_agents = [agent for agent in agents if agent.get_id() in agent_ids]
        statement_list, log_list = super().generate(clustered_agents)
        log_list[-1]["clustered_agent_ids"] = agent_ids
        return statement_list, log_list


class BalancedKMeansGenerator(CoTGenerator):
    """
    Cluster agents based on tag features. Generate 1 statement per cluster.
    """

    def __init__(
        self,
        *,
        cluster_size: int,
        openai_seed: int = 0,
        seed: int = 0,
        prompt_type: str = "v6",
        statement_question_text: str = DEFAULT_STATEMENT_QUESTION_TEXT,
        num_threads: int = 10,
        temperature: float = 0,
    ):
        super().__init__(
            prompt_type=prompt_type,
            openai_seed=openai_seed,
            statement_question_text=statement_question_text,
            temperature=temperature,
        )
        self.cluster_size = cluster_size
        self.seed = seed  # not the openai seed, other sources of randomness
        self.random = Random(seed)
        self.num_threads = num_threads

    def generate(self, agents: list[Agent]) -> tuple[str, list[LLMLog]]:
        assert (
            len(agents) >= self.cluster_size
        ), "Number of agents must be >= cluster_size"
        for agent in agents:
            assert hasattr(agent, "tags"), "agent.tag must contain dict of tags"

        data = [list(agent.tags.values()) for agent in agents]
        num_clusters = len(agents) // self.cluster_size
        clusters, _ = minsize_kmeans(
            data, k=num_clusters, min_size=self.cluster_size, random_obj=self.random
        )
        assert (
            len(set(clusters)) == num_clusters
        ), f"len(set(clusters))={len(clusters)} does not match num_clusters={num_clusters}"

        statements = []
        logs = []

        if self.num_threads > 1:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=self.num_threads
            ) as executor:
                future_to_data = {
                    executor.submit(
                        super().generate,
                        [
                            agent
                            for i, agent in enumerate(agents)
                            if clusters[i] == cluster_num
                        ],
                    ): {
                        "cluster_num": cluster_num,
                        "clustered_agent_ids": [
                            agent.get_id()
                            for i, agent in enumerate(agents)
                            if clusters[i] == cluster_num
                        ],
                    }
                    for cluster_num in set(clusters)
                }

                for future in concurrent.futures.as_completed(future_to_data):
                    statement_list, log_list = future.result()
                    log_list[-1]["cluster_num"] = future_to_data[future]["cluster_num"]
                    log_list[-1]["clustered_agent_ids"] = future_to_data[future][
                        "clustered_agent_ids"
                    ]
                    statements.extend(statement_list)
                    logs.extend(log_list)
        else:
            for cluster_num in set(clusters):
                clustered_agents = [
                    agent
                    for i, agent in enumerate(agents)
                    if clusters[i] == cluster_num
                ]
                statement_list, log_list = super().generate(clustered_agents)
                log_list[-1]["cluster_num"] = cluster_num
                log_list[-1]["clustered_agent_ids"] = [
                    agent.get_id() for agent in clustered_agents
                ]
                statements.extend(statement_list)
                logs.extend(log_list)

        return statements, logs
