import pandas as pd
from generative_social_choice.utils.helper_functions import (
    get_base_dir_path,
)
from generative_social_choice.queries.agent_helper_functions import (
    create_agent,
)
from generative_social_choice.utils.llm_tools import (
    GPT,
)

from generative_social_choice.utils.helper_functions import get_time_string


from generative_social_choice.queries.gen_cot import (
    DEFAULT_STATEMENT_QUESTION_TEXT,
)


def main():
    ## Load data ##

    dataset = "data/survey_data/abortion_generation_20240808_cleaned.csv"
    df = pd.read_csv(get_base_dir_path() / dataset)
    df["user_id"] = df["user_id"].astype(str)

    disc_query_prompt_type = "v2"
    disc_query_type = "pure_fewshot"

    agents = []
    agent_id_to_agent = {}
    for id in df["user_id"].unique():
        user_data = df[df["user_id"] == id][
            [
                "question_text",
                "statement",
                "json_choices",
                "choice_numeric",
                "choice",
                "text",
            ]
        ].reset_index(drop=True)
        agent = create_agent(
            id=str(id),
            user_data=user_data,
            model="gpt-4o-2024-05-13",
            disc_query_type=disc_query_type,
            prompt_type=disc_query_prompt_type,
        )
        agents.append(agent)
        agent_id_to_agent[str(id)] = agent

    ## Extract survey question that asks user for statement ##
    statement_question_substring = (
        "Summarize your position on abortion in your own words."
    )
    steps_with_substring = df[
        df["question_text"].str.contains(statement_question_substring)
    ]
    if len(steps_with_substring["question_text"].unique()) == 1:
        statement_question_text = (
            steps_with_substring["question_text"].unique()[0].replace("\n", "")
        )
    else:
        statement_question_text = (
            DEFAULT_STATEMENT_QUESTION_TEXT  # Default backup question text
        )

    ## Set up llm ##

    llm = GPT(model="gpt-4o-2024-05-13", openai_seed=0)

    system_prompt_zeroshot = f"""Write in bullet points five different beliefs that people from the US might have about abortion. Each belief should be written such that as many people as possible would agree with it. They should sound like sentences a real person would say, written in the first person. They should be written like answers to the following survey question:\n{statement_question_text}"""  # noqa: E501

    system_prompt_oneshot = (
        system_prompt_zeroshot
        + """\n\nTo help you better understand typical beliefs that people from the US have on abortion, attached are survey responses from a representative sample."""  # noqa: E501
    )

    agents_data_str = ""
    for i, agent in enumerate(agents):
        agents_data_str += f"Person {i+1}\n"
        agents_data_str += str(
            agent.data[
                agent.data["statement"].isna()
            ]  # this filters out rating questions
            .dropna(axis=1)
            .to_json(orient="records")
        )
        # note: in the paper experiments, _to_json() was mistakenly omitted
        # however this is unlikely to affect the results
        agents_data_str += "\n\n"

    num_agents = len(agents)

    prompt_oneshot = (
        f"""Survey responses from {num_agents} people:\n\n{agents_data_str}"""
    )

    print("Generating 0-shot slate... (used in the generation survey)")

    response, _, log = llm.call(
        messages=[
            {"role": "system", "content": system_prompt_zeroshot},
        ]
    )

    pd.DataFrame([log]).to_csv(
        get_base_dir_path()
        / f"experiment_logs/{get_time_string()}__baseline_slate_generation.csv"
    )

    print(response)

    print("Generating 1-shot slate... (used in the validation survey)")

    response, _, log = llm.call(
        messages=[
            {"role": "system", "content": system_prompt_oneshot},
            {"role": "user", "content": prompt_oneshot},
        ]
    )

    pd.DataFrame([log]).to_csv(
        get_base_dir_path()
        / f"experiment_logs/{get_time_string()}__baseline_slate_validation.csv"
    )

    print(response)


if __name__ == "__main__":
    main()
