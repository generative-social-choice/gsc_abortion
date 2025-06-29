from ast import literal_eval

from generative_social_choice.queries.query_interface import Agent
import pandas as pd
from generative_social_choice.queries.disc_pure_fewshot import PureFewshotAgent
from typing import Literal, Optional
from generative_social_choice.queries.prompts.disc_pure_fewshot_prompts import (
    get_score_col_from_prompt_type as get_score_col_from_prompt_type_pure_fewshot,
)


def get_score_col(prompt_type: str, disc_query_type: Literal["cot", "fewshot"]) -> str:
    if disc_query_type == "pure_fewshot":
        return get_score_col_from_prompt_type_pure_fewshot(prompt_type)
    else:
        raise NotImplementedError


def prompt_type_compatible_with_logprobs(
    disc_query_type: Literal["fewshot", "cot", "pure_fewshot"], prompt_type: str
) -> bool:
    if disc_query_type == "pure_fewshot":
        return True  # always compatible
    else:
        raise NotImplementedError


def create_agent(
    id: str,
    user_data: pd.DataFrame,
    model: str,
    prompt_type: str,
    disc_query_type="pure_fewshot",
    approval_levels: Optional[
        dict[str, int]
    ] = None,  # if not present, try to get from dataframe
    allow_empty_voting_data: bool = False,  # only True if making dummy agents for non-slate generation experiments
) -> Agent:
    approval_levels_present = [
        choices
        for choices in user_data["json_choices"].unique()
        if not pd.isna(choices)
    ]
    if approval_levels is None:
        # popping because: there are datasets with two different scales. This picks the last scale (typically the one used for zero shot slate)
        approval_levels = {
            choice: i
            for i, choice in enumerate(literal_eval(approval_levels_present[-1]))
        }

    approval_levels_strings = []  # all json_choices strings that decode to the given approval_levels
    for choices in approval_levels_present:
        decoded_levels = {choice: i for i, choice in enumerate(literal_eval(choices))}
        if decoded_levels == approval_levels:
            approval_levels_strings.append(choices)

    if disc_query_type == "pure_fewshot":
        freetext_data = (
            user_data[~user_data["json_choices"].isin(approval_levels_strings)]
            .dropna(axis=1, how="all")
            .dropna(axis=0, how="any")
        )
        voting_data = user_data[
            user_data["json_choices"].isin(approval_levels_strings)
        ].dropna(axis=1)
        return PureFewshotAgent(
            id=id,
            freetext_data=freetext_data,
            voting_data=voting_data,
            prompt_type=prompt_type,
            model=model,
            allow_empty_voting_data=allow_empty_voting_data,
        )
    else:
        raise NotImplementedError
