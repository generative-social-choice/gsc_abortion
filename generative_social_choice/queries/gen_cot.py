import json
from generative_social_choice.queries.prompts.gen_cot_prompts import (
    get_statement_col_from_prompt_type,
    get_validator_from_prompt_type,
)
from generative_social_choice.queries.query_interface import Agent, Generator
from generative_social_choice.utils.llm_tools import (
    LLMLog,
)
from generative_social_choice.queries.prompts.gen_cot_prompts import (
    get_system_prompt_from_prompt_type,
    get_prompt_template_from_prompt_type,
)
from pydantic import ValidationError
from json.decoder import JSONDecodeError

from generative_social_choice.utils.llm_tools import GPT
from typing import Optional

DEFAULT_MODEL = "gpt-4o-2024-05-13"
DEFAULT_TEMPERATURE = 0

DEFAULT_STATEMENT_QUESTION_TEXT = "Write your detailed opinion on this topic. Please be precise and convincing. (Please write about 3 sentences)"

MAX_REGENERATION_TRIES = 20
DEFAULT_SEED = 0  # None


class CoTGenerator(Generator):
    def __init__(
        self,
        prompt_type: str = "v6",
        statement_question_text: str = DEFAULT_STATEMENT_QUESTION_TEXT,
        temperature: float = DEFAULT_TEMPERATURE,
        max_regeneration_tries: int = MAX_REGENERATION_TRIES,
        openai_seed: Optional[int] = DEFAULT_SEED,
    ):
        self.llm = GPT(
            temperature=temperature,
            openai_seed=openai_seed,
            model="gpt-4o-2024-05-13",
            response_format={"type": "json_object"},
        )
        self.prompt_type = prompt_type
        self.statement_question_text = statement_question_text
        self.temperature = temperature
        self.max_regeneration_tries = max_regeneration_tries

    def generate(
        self,
        agents: list[Agent],
    ) -> tuple[str, list[LLMLog]]:
        user_descriptions = ""
        for agent in agents:
            user_descriptions += (
                f"Agent {agent.get_id()}: {agent.get_description()}\n\n"
            )

        prompt_template = get_prompt_template_from_prompt_type(
            prompt_type=self.prompt_type
        )
        system_prompt = get_system_prompt_from_prompt_type(prompt_type=self.prompt_type)
        system_prompt = system_prompt.format(
            statement_question_text=self.statement_question_text
        )
        prompt = prompt_template.format(user_descriptions=user_descriptions)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        validator = get_validator_from_prompt_type(prompt_type=self.prompt_type)

        logs = []

        for try_idx in range(self.max_regeneration_tries):
            if try_idx > 0:
                # Keep gradually decreasing temperature to be 0
                # temperature = self.temperature * (
                #     1 - (try_idx + 1) / self.max_regeneration_tries
                # )
                # Keep incrementing openai_seed
                openai_seed = self.llm.openai_seed + try_idx
                local_params = {"openai_seed": openai_seed}
                # local_params = {"openai_seed": openai_seed, "temperature": temperature}
            else:
                local_params = {}

            # Make LLM call
            response, _, log = self.llm.call(messages=messages, **local_params)

            try:
                response_json = json.loads(response)
            except JSONDecodeError as e:
                log["json_decode_error"] = str(e)
                logs.append(log)
                continue

            try:
                _ = validator(**response_json)
            except ValidationError as e:
                log["validation_error"] = str(e)
                logs.append(log)
                continue
            else:
                logs.append(log)

                # This will always work because we validated
                statement = response_json.get(
                    get_statement_col_from_prompt_type(prompt_type=self.prompt_type)
                )

                return [statement], logs
        else:
            colname = get_statement_col_from_prompt_type(prompt_type=self.prompt_type)
            if colname in response:
                raw_response = response.split(colname)[1]
            else:
                raw_response = response
            print(
                f"Warning: could not parse LLM response. best attempt at parsing={raw_response}"
            )
            return [raw_response], logs
