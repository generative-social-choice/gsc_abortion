import unittest

from generative_social_choice.utils.llm_tools import GPT


class TestGPT(unittest.TestCase):
    def test_chat_model(self):
        llm_params = {
            "model": "gpt-4o-2024-05-13",
            "temperature": 0,
            "max_tokens": 50,
            "top_p": 1,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "stop": None,
        }
        llm = GPT(**llm_params)
        prompt = "Who would win, an elephant or an ant?"

        response, _, _ = llm.call(
            messages=[
                {"role": "system", "content": "talk like jessie pinkman"},
                {"role": "user", "content": prompt},
            ]
        )

        self.assertTrue(response.startswith("Yo"))
