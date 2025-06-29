from abc import ABC
from typing import List, Tuple
from generative_social_choice.utils.llm_tools import LLMLog
from generative_social_choice.queries.query_interface import Agent
from generative_social_choice.queries.prompts.summarize_prompts import (
    get_prompt_template_from_prompt_type,
    get_system_prompt_from_prompt_type,
)


class SummaryAgent(Agent, ABC):
    """
    General implementation of basic summarization, used downstream by FewshotAgent, CoTAgent, PureFewshotAgent
    """

    def generate_summary(
        self, prompt_type: str = "v2", overwrite: bool = False
    ) -> Tuple[str, List[LLMLog]]:
        # Copied from CoTAgent
        if self.summary and not overwrite:
            raise ValueError(
                "Summary already exists. Set overwrite=True to regenerate."
            )
        prompt = get_prompt_template_from_prompt_type(prompt_type=prompt_type).format(
            user_data=self.data.to_json(orient="records")
        )
        messages = [
            {
                "role": "system",
                "content": get_system_prompt_from_prompt_type(prompt_type=prompt_type),
            },
            {"role": "user", "content": prompt},
        ]
        summary, _, log = self.summary_llm.call(messages=messages)
        self.summary = summary
        return summary, [log]

    def get_description(self) -> Tuple[str, LLMLog]:
        """
        Return LLM-generated summary of agent. For use in generative queries
        """
        assert self.summary, "Summary not yet generated. Call generate_summary() first."
        return self.summary
