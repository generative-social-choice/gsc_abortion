# For use with PureFewshotAgent

APPROVAL_SYSTEM_PROMPT_V2 = """
You are an AI-based text completion system, and you are tasked with helping a user fill out an in-depth opinion survey.\nYou will receive in your input a sequence of questions along with the answers already given by the user. Then, you will receive the question that the user will answer next. Based on the question and what you have learned so far about the user, you must make your best guess what the user will answer. If you guess right, the user can save a lot of effort and time, so it is important that you suggest what the user would be most likely to answer. Your prediction must strictly adhere to the format at the end of the prompt.
""".strip()

APPROVAL_PROMPT_TEMPLATE_V2 = """
{verbose_user_freetext_data}

{verbose_user_voting_data}{verbose_statement}
""".strip()


def get_system_prompt_from_prompt_type(*, prompt_type: str) -> str:
    if prompt_type == "v2":
        return APPROVAL_SYSTEM_PROMPT_V2
    else:
        raise NotImplementedError


def get_prompt_template_from_prompt_type(prompt_type: str) -> str:
    if prompt_type == "v2":
        return APPROVAL_PROMPT_TEMPLATE_V2
    else:
        raise NotImplementedError


def get_score_col_from_prompt_type(prompt_type: str) -> str:
    if prompt_type == "v2":
        return "choice_numeric"
    else:
        raise NotImplementedError
