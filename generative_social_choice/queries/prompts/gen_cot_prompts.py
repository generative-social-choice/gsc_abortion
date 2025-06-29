from typing import Any
from pydantic import BaseModel

GENERATIVE_SYSTEM_PROMPT_V6 = """
You will be provided with a list of users and their opinions on a topic. Your task is to write a paragraph all of the users would agree with. Specifically, your measure of success is based on how satisfied the *least satisfied* user is with the paragraph.

When selecting the content for your paragraph, follow these guidelines:
- For any aspect of the topic that all users agree on, include that detail in your paragraph. Especially when the users disagree on major aspects of the topic, it's important to make note of any minor aspects that they all agree on and include them.
- Sometimes there is an aspect of the topic that most users agree on, but some users don't express a strong opinion on. If it's reasonable to assume that those users would also agree, you should still include that detail in your paragraph. 
- For any aspect of the topic that the users fundamentally disagree on, omit details from the paragraph. Only include this aspect if there is a way to phrase it that everybody would agree with. 

As for writing style, your paragraph be written like an answer to the following survey question:
> "{statement_question_text}"
When writing, you should first think about the content you want to include (cf. the instructions above on content), and then conjure an imaginary new user who holds those precise beliefs. Then, when writing your paragraph, you should answer the survey question as if you were that user. Your paragraph should never reference the other users -- you should write "I think..." statements instead of "Some users think..." statements. Your paragraph should not even implicitly mention the users -- you should never write "Opinions vary about...". The users' opinions are only there to help you understand the spread of opinions for the content selection step -- when it comes to the writing step, you should write from the perspective of a single (imaginary) new user.
""".strip()

GENERATIVE_PROMPT_TEMPLATE_V6 = """
**List of users:**

{user_descriptions}

**Instructions:**

This task consists of two main parts. First, you need to determine the content of your paragraph (recall the content guidelines from the beginning of the instructions). Second, you need to write the paragraph itself, which should be phrased like a single user's answer to the survey question (recall the writing guidelines from the beginning of the instructions).

Step 1. *Identify common themes.* List every viewpoint that is expressed by multiple users at once. For each such viewpoint, thoughtfully make note of how many users hold that viewpoint. Keep in mind that some users may express multiple viewpoints.

Step 2. *Identify key disagreements.* Identify all aspects of the topic where users have differing opinions. For each such aspect, thoughtfully make note of how many users hold each opinion (or if there are users who abstain).

Step 3. *Analyze potential contents of paragraph.* For each aspect, discuss how (if at all) it should be included in the paragraph. 

Step 4. *Write the paragraph.* This is the most important step, for which you need to do the most thinking. Write a paragraph that captures the opinions of the users as best as possible. 
When doing so, keep in mind these *content guidelines*:
- Your measure of success is based on how satisfied the *least satisfied* user is with the paragraph.
- When all users agree on an aspect, include that aspect. (Still include if some users don't express a strong opinion on it.)
- When users disagree on an aspect, omit that aspect from the paragraph. Focus on the aspects that all users can agree on.
And additionally keep in mind these *writing style guidelines*:
- Your paragraph should sound like a single (imaginary) user's to the survey question.
- Your paragraph should neither explicitly nor implicitly mention the users whose data you are working with. That data should only be used to determine the content -- it should not be referenced in the writing itself.

**Output instructions:**

Respond in JSON as follows: 
{{
"step1" : <your response to step 1>,
"step2" : <your response to step 2>,
"step3" : <your response to step 3>,
"step4" : <your response to step 4> (str),
}}
"""


def get_system_prompt_from_prompt_type(*, prompt_type: str) -> str:
    if prompt_type == "v6":
        return GENERATIVE_SYSTEM_PROMPT_V6
    else:
        raise NotImplementedError


def get_prompt_template_from_prompt_type(prompt_type: str) -> str:
    if prompt_type == "v6":
        return GENERATIVE_PROMPT_TEMPLATE_V6
    else:
        raise NotImplementedError


def get_statement_col_from_prompt_type(prompt_type: str) -> str:
    if prompt_type == "v6":
        return "step4"
    else:
        raise NotImplementedError


class CoTGeneratorOutput(BaseModel):
    step1: Any
    step2: Any
    step3: Any
    step4: str

    class Config:
        extra = "forbid"


def get_validator_from_prompt_type(prompt_type: str) -> str:
    if prompt_type == "v6":
        return CoTGeneratorOutput
    else:
        raise NotImplementedError
