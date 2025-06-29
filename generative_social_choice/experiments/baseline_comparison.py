from collections import Counter

import pandas as pd

from generative_social_choice.utils.helper_functions import get_base_dir_path

import json
from itertools import product
from math import floor, ceil
from typing import Dict, List, Tuple, TypeVar, Optional

from gurobipy import Model, quicksum, GRB
from tqdm import tqdm

from generative_social_choice.queries.query_interface import Agent
from generative_social_choice.utils.llm_tools import LLMLog, GPT


import concurrent.futures

# define agent_id_type, which could be any type
agent_id_type = TypeVar("agent_id_type")


class LLMBadResult(Exception):
    pass


def optimize_assignment(
    utility_matrix: dict[str, dict[agent_id_type, float]],
) -> Dict[agent_id_type, str]:
    """Given a utility matrix, find the optimal balanced assignment of agents to statements.

    :param utility_matrix: A dictionary mapping statements to dictionaries mapping agent IDs to utility values.
    :return: a dictionary mapping agents to their assigned statement.
    """
    statements = list(utility_matrix.keys())
    agents = list(utility_matrix[statements[0]].keys())

    m = Model()
    m.setParam("OutputFlag", 0)
    assignment_vars = {}
    for agent in agents:
        assignment_vars[agent] = {
            statement: m.addVar(vtype=GRB.BINARY, obj=utility_matrix[statement][agent])
            for statement in statements
        }
        m.addConstr(quicksum(assignment_vars[agent].values()) == 1)
    for statement in statements:
        m.addConstr(
            quicksum(assignment_vars[agent][statement] for agent in agents)
            >= floor(len(agents) / len(statements))
        )
        m.addConstr(
            quicksum(assignment_vars[agent][statement] for agent in agents)
            <= ceil(len(agents) / len(statements))
        )

    m.setObjective(
        quicksum(
            utility_matrix[statement][agent] * assignment_vars[agent][statement]
            for statement in statements
            for agent in agents
        ),
        GRB.MAXIMIZE,
    )
    m.optimize()

    assignment = {}
    for agent in agents:
        for statement in statements:
            if assignment_vars[agent][statement].x > 0.5:
                assignment[agent] = statement
                break
        assert agent in assignment

    return assignment


def get_assignment_utilities(
    utility_matrix: dict[str, dict[agent_id_type, float]],
    assignment: dict[agent_id_type, str],
) -> Dict[agent_id_type, float]:
    list_of_utils = [
        (agent, utility_matrix[matched_statement][agent])
        for agent, matched_statement in assignment.items()
    ]
    list_of_utils.sort(key=lambda tpl: tpl[1], reverse=True)
    return dict(list_of_utils)


def get_utility_matrix_for_fixed_slate(
    slate: list[str],
    agents: list[Agent],
    num_threads: int = 10,
) -> Tuple[Dict[str, Dict[agent_id_type, float]], List[LLMLog]]:
    log = []
    utility_matrix = {statement: {} for statement in slate}

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_data = {
            executor.submit(agent.get_approval, statement): {
                "statement": statement,
                "agent_id": agent.get_id(),
            }
            for statement, agent in product(slate, agents)
        }

        for future in tqdm(
            concurrent.futures.as_completed(future_to_data), total=len(future_to_data)
        ):
            data = future_to_data[future]
            statement = data["statement"]
            agent_id = data["agent_id"]
            utility_matrix[statement][agent_id], new_log = future.result()
            log.extend(new_log)

    return utility_matrix, log


def get_zero_shot_slate(
    num_statements: int,
    topic: Optional[str] = None,
    custom_prompt: Optional[str] = None,
) -> Tuple[List[str], List[LLMLog]]:
    if topic is None and custom_prompt is None:
        raise ValueError("Either topic or custom_prompt must be set.")
    if topic is not None and custom_prompt is not None:
        raise ValueError("Either topic or custom_prompt can’t both be set.")
    if custom_prompt is None:
        prompt = f"""Write in bullet points {num_statements} different beliefs that people from the US might have about {topic}.
Each belief should be written such that as many people as possible would agree with it.
They should sound like sentences a real person would say, written in the first person.
Each belief should be three sentences long."""
    else:
        prompt = custom_prompt

    prompt += """\n
Your output should be a JSON object with the following shape:
{{"belief1": "<belief 1>", …, "belief{num_statements}": "<belief {num_statements}>"}}.    
"""

    llm = GPT(
        temperature=0,
        model="gpt-4o-2024-05-13",
        response_format={"type": "json_object"},
        seed=0,
    )
    response, _, log = llm.call(prompt=prompt)

    parsed_response = json.loads(response)
    if len(parsed_response) != num_statements:
        raise LLMBadResult(
            f"LLM generated a slate with the wrong number of statements: len({response}) != {num_statements}.\nLog:\n{repr(log)}"
        )

    slate = list(parsed_response.values())
    return slate, log


def main():
    slates = {
        "baseline": [
            "I believe abortion should be legal because it is a woman's right to choose what happens with her body. It is important for maintaining reproductive freedom and ensuring safe and accessible healthcare options. Women need to make decisions that are best for them and their families without government interference.",
            "In my opinion, abortion should be illegal except in cases where the mother's life is at risk or in instances of rape or incest. This stance protects unborn children while allowing necessary exceptions. It's about balancing moral concerns with compassion for those in difficult situations.",
            "Abortion should be legal up to a certain point in the pregnancy, such as the first or second trimester. After that, I think it needs to be restricted unless there are severe medical reasons. Society needs to find a middle ground that respects both a woman's right to choose and the potential life of the fetus.",
            "I think abortion should be legal and accessible at all stages of pregnancy. Women need to have control over their reproductive health for various personal and medical reasons. Restrictions can force women into unsafe or undesirable circumstances.",
            "Abortion should be illegal in all cases, as I believe it is morally wrong and equivalent to ending a potential life. Society should look for alternative solutions such as adoption and support for pregnant women. We need to value and protect all human life, starting from conception.",
        ],
        "our slate": [
            "I believe that abortion should be legal and that a woman has the right to choose what she does with her body. It is crucial for the decision to have an abortion to remain a healthcare decision between a woman and her doctor, free from political interference. Society should respect and uphold these rights to ensure women's autonomy and wellbeing.",
            "I believe that abortion should be legal and accessible to everyone, as it is essential healthcare. It is critical for women to have control over their own bodies and make decisions about abortion without government interference. Safe and legal access to abortion ensures that women can make the best choices for their health and well-being.",
            "I believe that abortion should be illegal in most cases and only allowed under specific circumstances. It is morally wrong and equates to taking a life, as I believe in the sanctity of human life starting from conception. People should take responsibility for their actions and should never use abortion as a form of birth control.",
            "I believe that abortion should be legal and that women should have the right to make decisions about their own bodies. The decision to have an abortion should be a private matter, free from societal judgment, as it's a crucial aspect of women's health and safety. Society should ensure that abortions are safe, legal, and accessible, respecting the individual's autonomy and privacy in making such decisions.",
            "I believe that abortion should not be used as a form of birth control. However, it should be legally permissible in cases where the mother's life is in danger, and in instances of rape or incest within an early timeframe. Furthermore, there should be robust educational efforts to prevent unwanted pregnancies and ensure people are informed about the complexities and consequences of abortion.",
        ],
    }

    abbreviations = {
        "I believe abortion should be legal because it is a woman's right to choose what happens with her body. It is important for maintaining reproductive freedom and ensuring safe and accessible healthcare options. Women need to make decisions that are best for them and their families without government interference.": "legal because it is a woman's right",
        "In my opinion, abortion should be illegal except in cases where the mother's life is at risk or in instances of rape or incest. This stance protects unborn children while allowing necessary exceptions. It's about balancing moral concerns with compassion for those in difficult situations.": "illegal except in cases",
        "Abortion should be legal up to a certain point in the pregnancy, such as the first or second trimester. After that, I think it needs to be restricted unless there are severe medical reasons. Society needs to find a middle ground that respects both a woman's right to choose and the potential life of the fetus.": "legal up to a certain point",
        "I think abortion should be legal and accessible at all stages of pregnancy. Women need to have control over their reproductive health for various personal and medical reasons. Restrictions can force women into unsafe or undesirable circumstances.": "legal and accessible at all stages",
        "Abortion should be illegal in all cases, as I believe it is morally wrong and equivalent to ending a potential life. Society should look for alternative solutions such as adoption and support for pregnant women. We need to value and protect all human life, starting from conception.": "illegal in all cases",
        "I believe that abortion should be legal and that a woman has the right to choose what she does with her body. It is crucial for the decision to have an abortion to remain a healthcare decision between a woman and her doctor, free from political interference. Society should respect and uphold these rights to ensure women's autonomy and wellbeing.": "legal and that a woman has the right",
        "I believe that abortion should be legal and accessible to everyone, as it is essential healthcare. It is critical for women to have control over their own bodies and make decisions about abortion without government interference. Safe and legal access to abortion ensures that women can make the best choices for their health and well-being.": "legal and accessible to everyone",
        "I believe that abortion should be illegal in most cases and only allowed under specific circumstances. It is morally wrong and equates to taking a life, as I believe in the sanctity of human life starting from conception. People should take responsibility for their actions and should never use abortion as a form of birth control.": "illegal in most cases",
        "I believe that abortion should be legal and that women should have the right to make decisions about their own bodies. The decision to have an abortion should be a private matter, free from societal judgment, as it's a crucial aspect of women's health and safety. Society should ensure that abortions are safe, legal, and accessible, respecting the individual's autonomy and privacy in making such decisions.": "legal and that women should have the right",
        "I believe that abortion should not be used as a form of birth control. However, it should be legally permissible in cases where the mother's life is in danger, and in instances of rape or incest within an early timeframe. Furthermore, there should be robust educational efforts to prevent unwanted pregnancies and ensure people are informed about the complexities and consequences of abortion.": "not be used as a form of birth control",
    }
    assert len(set(abbreviations.keys())) == 10
    assert len(set(abbreviations.values())) == 10
    for k, v in abbreviations.items():
        assert v in k, f"{v}"
        assert k in [x for y in slates.values() for x in y]
        for statement in [x for y in slates.values() for x in y]:
            if statement != k:
                assert v not in statement

    df = pd.read_csv(
        get_base_dir_path()
        / "data/survey_data/abortion_validation_20240809_cleaned.csv"
    )

    assert df["user_id"].nunique() == 100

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

    utils_by_slate = {}
    ass_by_slate = {}
    for slate_name, slate in slates.items():
        slate_utils = {
            stmt: utils for stmt, utils in statement_utils.items() if stmt in slate
        }
        ass = optimize_assignment(slate_utils)
        ass_by_slate[slate_name] = ass
        utils = get_assignment_utilities(slate_utils, ass)
        utils_by_slate[slate_name] = utils
        print(slate_name, sum(utils.values()), Counter(utils.values()))


if __name__ == "__main__":
    main()
