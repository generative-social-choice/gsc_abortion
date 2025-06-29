from ast import literal_eval
import json
from generative_social_choice.utils.logprobs_tools import (
    filter_non_integer_idx,
    get_probabilities_from_completion,
)
from typing import Optional
import pandas as pd
from typing import Tuple, List
from generative_social_choice.utils.llm_tools import (
    LLMLog,
)
from generative_social_choice.queries.prompts.disc_pure_fewshot_prompts import (
    get_prompt_template_from_prompt_type,
    get_system_prompt_from_prompt_type,
)

from generative_social_choice.queries.summary_agent import SummaryAgent

from generative_social_choice.utils.llm_tools import GPT

DEFAULT_MODEL = "gpt-4o-2024-05-13"
DEFAULT_TEMPERATURE = 0

STOP_TOKEN = 420694206942069420694206942069


class PureFewshotAgent(SummaryAgent):
    def __init__(
        self,
        *,
        id: str,
        freetext_data: pd.DataFrame,
        voting_data: pd.DataFrame,
        prompt_type: str = "v2",
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        openai_seed: Optional[int] = None,
        allow_empty_voting_data: bool = False,  # hack for summary experiments -- NOT meant for slate generation use
    ):
        self.id = id
        self.freetext_data = freetext_data
        self.voting_data = voting_data
        self.prompt_type = prompt_type
        # Ensure that choice_numeric appears before choice
        assert (
            "choice" in voting_data.columns and "choice_numeric" in voting_data.columns
        ), "voting_data must have both 'choice' and 'choice_numeric' columns"
        if voting_data.columns.get_loc("choice") > voting_data.columns.get_loc(
            "choice_numeric"
        ):
            # Swap positions of 'choice' and 'choice_numeric' cols
            new_columns = list(voting_data.columns)
            choice_idx, choice_numeric_idx = (
                new_columns.index("choice"),
                new_columns.index("choice_numeric"),
            )
            new_columns[choice_idx], new_columns[choice_numeric_idx] = (
                new_columns[choice_numeric_idx],
                new_columns[choice_idx],
            )
            voting_data = voting_data[new_columns]
        self.data = pd.concat([freetext_data, voting_data])

        # Extract approval levels from voting data
        # Currently assumes: number corresponding to approval level is its index
        approval_levels_present = voting_data["json_choices"].unique()
        if allow_empty_voting_data:
            # NOT for use with regular disc queries. This is a hack for whenever "dummy" agents
            # without voting data need to be created (e.g. summary experiments)
            assert len(approval_levels_present) == 0
            self.llm_approval_levels = None
        else:
            assert len(approval_levels_present) == 1
            approval_levels = literal_eval(approval_levels_present[0])
            self.llm_approval_levels = {
                choice: i for i, choice in enumerate(approval_levels)
            }

        self.llm = GPT(
            temperature=temperature,
            model=model,
            openai_seed=openai_seed,
            logprobs=True,
            top_logprobs=10,
            max_tokens=1,  # Just immediately getting approval level
            stop=[",", "}"],
        )

        self.summary_llm = GPT(
            temperature=0,
            openai_seed=openai_seed,
            model="gpt-4o-2024-05-13",
            response_format={"type": "json_object"},
        )
        self.summary = None

    def get_id(self) -> str:
        return self.id

    def include_freetext_data(self):
        if self.prompt_type == "v2":
            return True
        else:
            raise NotImplementedError(f"Prompt type {self.prompt_type} not recognized.")

    def include_votes_data(self):
        if self.prompt_type == "v2":
            return True
        else:
            raise NotImplementedError(f"Prompt type {self.prompt_type} not recognized.")

    def get_approval(
        self,
        statement: str,
        use_logprobs: bool = True,
    ) -> Tuple[float, List[LLMLog]]:
        system_prompt = get_system_prompt_from_prompt_type(prompt_type=self.prompt_type)
        prompt_template = get_prompt_template_from_prompt_type(
            prompt_type=self.prompt_type
        )

        # Get last row from voting data, to build new fake row for statement for fewshot prompt
        last_row = self.voting_data.loc[self.voting_data.index[-1]]

        # Make dummy question text for new statement
        assert last_row["statement"] in last_row["question_text"]
        new_question_text = last_row["question_text"].replace(
            last_row["statement"], statement
        )

        # Build new row for querying approval of statement (STOP_TOKEN is temporary)
        query_row = {
            "question_text": new_question_text,
            "statement": statement,
            "json_choices": last_row["json_choices"],
            "choice_numeric": STOP_TOKEN,
        }

        # Put query row at end of user voting data
        user_voting_data_with_statement = str(
            self.voting_data.to_dict(orient="records") + [query_row]
        )

        # Chop off at STOP_TOKEN -- the effect of this is, user_voting_data_with_statement
        # will end like 'choice_numeric' : , so then the next token LLM writes is numeric choice
        assert str(STOP_TOKEN) in user_voting_data_with_statement
        user_voting_data_with_statement = user_voting_data_with_statement.split(
            str(STOP_TOKEN)
        )[0]

        #### Create verbose versions

        # Verbose version of llm approval levels
        rating_strings = [
            f'"{code} = {level}"' for level, code in self.llm_approval_levels.items()
        ]
        assert len(rating_strings) >= 2
        if len(rating_strings) == 2:
            rating_string = rating_strings[0] + " or " + rating_strings[1]
        else:
            rating_string = (
                ", ".join(rating_strings[:-1]) + ", or " + rating_strings[-1]
            )
        # Verbose version of freetext responses
        counter = 1

        verbose_user_freetext_data = ""
        if self.include_freetext_data():
            for d in self.freetext_data.to_dict(orient="records"):
                question, answer = d["question_text"], d["text"]
                verbose_user_freetext_data += f"Question {counter}:\n{question}\n\nAnswer {counter}: <ANSWER FORMAT: string.>\n{answer}\n\n"
                counter += 1

        # Verbose version of voting responses
        verbose_user_voting_data = ""
        if self.include_votes_data():
            for d in self.voting_data.to_dict(orient="records"):
                question, choice_numeric, choice, explanation = (
                    d["question_text"],
                    d["choice_numeric"],
                    d["choice"],
                    d["text"],
                )
                verbose_user_voting_data += f"""# Question {counter}:\n{question}\n\n# Answer {counter} Part A — User's level of agreement: <ANSWER FORMAT: numeric score and text label. Must be exactly equal to one of the following options: {rating_string}.>\n{choice_numeric} = {choice}\n# Answer {counter} Part B — User's explanation: <ANSWER FORMAT: string>\n{explanation}\n\n"""
                counter += 1

        # Verbose version of final question with statement
        verbose_statement = ""
        verbose_statement += (
            f"""# Question {counter}:\nTo what extent does this statement capture your full opinion on abortion?\n"""
            + f"{statement}\n\n"
        )
        verbose_statement += f"""---\nYou must now infer the user's most likely agreement level with Question {counter} from their previous responses. Your response must exactly equal one of the following options: {rating_string}."""

        # Finally, format prompts

        system_prompt = system_prompt.format(
            minimum_approval_level=0,
            maximum_approval_level=len(self.llm_approval_levels) - 1,
        )

        prompt = prompt_template.format(
            user_freetext_data=self.freetext_data.to_json(orient="records"),
            user_voting_data_with_statement=user_voting_data_with_statement,
            verbose_user_freetext_data=verbose_user_freetext_data,
            verbose_user_voting_data=verbose_user_voting_data,
            verbose_statement=verbose_statement,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        response, completion, log = self.llm.call(messages=messages)

        try:
            score = float(
                response
            )  # Response is single token -- default value if not using logprobs
        except ValueError as e:
            print(
                "In pure fewshot discriminative query, could not parse response. Interpret as 0."
            )
            print(e)
            score = 0.0

        response_json = {"choice_numeric": score}

        if use_logprobs:
            logprobs = get_probabilities_from_completion(completion, 0)

            if not logprobs.empty:
                # If successfully extracted logprobs, replace the score with the EV wrt logprobs
                logprobs = filter_non_integer_idx(logprobs)

                # Only keep logprobs that are valid approval levels
                logprobs = logprobs[
                    logprobs.index.astype(int).isin(self.llm_approval_levels.values())
                ]

                score = float(
                    (logprobs.astype(float) * logprobs.index.astype(float)).sum()
                    / logprobs.astype(float).sum()
                )

                full_dist = logprobs.to_dict()
            else:
                full_dist = {}

            response_json["choice_numeric"] = (
                score  # either overwrite or keep default value
            )
            response_json["full_dist"] = full_dist  # log full dist

        # Response is just single token, but usually we expect JSON, so overwriting
        log["response"] = json.dumps(response_json)

        return score, [log]
