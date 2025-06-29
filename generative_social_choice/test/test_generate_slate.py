import unittest

import pandas as pd
import random

from generative_social_choice.queries.agent_helper_functions import (
    create_agent,
)
from generative_social_choice.queries.gen_cot import CoTGenerator
from generative_social_choice.generate_scripts.generate_slate_ensemble_greedy import (
    generate_slate_ensemble_greedy,
)
from generative_social_choice.utils.helper_functions import get_base_dir_path


class TestGenerateSlate(unittest.TestCase):
    def test_generate_slate(self):
        num_agents = 3
        slate_size = 2

        random.seed(0)

        df = pd.read_csv(
            get_base_dir_path()
            / "data/survey_data/abortion_generation_20240808_cleaned.csv"
        )
        agent_id_to_summary = (
            pd.read_csv(
                get_base_dir_path()
                / "data/llm_data/2024-08-09-11:46:22__summaries__v2norating__abortion_generation_20240808/logs.csv"
            )
            .set_index("agent_id")["response"]
            .to_dict()
        )
        agents = []
        for id in df.user_id.unique():
            agent = create_agent(
                id=id,
                user_data=df[df.user_id == id],
                model="gpt-4o-2024-05-13",
                prompt_type="v2",
                disc_query_type="pure_fewshot",
            )
            agents.append(agent)
            agent.summary = agent_id_to_summary[id]
        agents = random.sample(agents, k=num_agents)

        generators = [
            CoTGenerator(openai_seed=0, temperature=0),
        ]

        slate, agents_round_matched, slate_utilities = generate_slate_ensemble_greedy(
            agents=agents,
            generators=generators,
            slate_size=slate_size,
        )
        self.assertEqual(len(slate), slate_size)
