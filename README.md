# Generative Social Choice: a study of public opinion on abortion

This repo contains the code and data associated with the most up-to-date version of the paper *Generative Social Choice* ([link to paper](https://arxiv.org/abs/2309.01291)). This study was conducted in August 2024. 

See also our [general audience report](https://procaccia.info/GenSoc_OpenAI_report.pdf), [EC 2024 paper](https://arxiv.org/abs/2309.01291v2), and [code and data](https://github.com/generative-social-choice/chatbot_personalization/) associated with an earlier November 2023 pilot study on chatbot personalization, as part of OpenAI's [Democratic Inputs to AI grant program](https://openai.com/index/democratic-inputs-to-ai-grant-program-update/).

Authors of *Generative Social Choice*: [Sara Fish](https://sara-fish.github.io/), [Paul Gölz](https://paulgoelz.de/), [David Parkes](https://parkes.seas.harvard.edu/), [Ariel Procaccia](https://procaccia.info/), [Gili Rusak](https://gilirusak.github.io/), [Itai Shapira](https://ishapira1.github.io/), and [Manuel Wüthrich](https://scholar.google.de/citations?user=7EWrVYIAAAAJ&hl=en). 

---

Researchers interested in building on this framework may also be interested in the follow-up paper [*Generative Social Choice: The Next Generation*](https://arxiv.org/abs/2505.22939) by Niclas Böhmer, Sara Fish, and Ariel Procaccia ([link to code](https://github.com/sara-fish/gen-soc-choice-next-gen)). 

## Setup instructions 

The code was tested using Python 3.12.7. 

**Step 0.** Set up a virtual environment, if applicable. 

**Step 1.** Install required dependencies. 
```bash
pip install pandas seaborn numpy gurobipy tqdm openai tenacity pulp scipy inflect tabulate 
```

**Step 2.** Install this package in development mode (run this me in the directory where this `README.md` is located).
```bash
pip install -e .
```

**Step 3.** Set your OpenAI API key to the enviornment variable `OPENAI_API_KEY_GENERATIVE_SOCIAL_CHOICE`. To verify it's set properly:
```bash
echo $OPENAI_API_KEY_GENERATIVE_SOCIAL_CHOICE
```

## Overview of codebase 

- `data/`
    - `llm_data`: anonymized logs from experiments from the paper 
    - `survey_data`: anonymized survey data collected from the study of public opinion on abortion
- `experiments/`: Experiment scripts (see below for more details)
- `generate_scripts/`: Methods for preprocessing the data (generating summaries and tags), generating a slate using our methodology, and generating a baseline slate
- `plots/`: Plotting code for all figures in the paper
- `queries/`: Implementation of LLM-based components (discriminative query, generative query, and preprocessing methods)
- `test/`: Simple test script for LLM calling and small slate generation
- `utils/`: Helper functions

## Quick scripts 

To run quick tests (to verify that the OpenAI API calls and queries work):
```bash
python -m unittest 
```

To generate all figures from the paper at once:
```bash
python plots/plot_all.py 
```

## Reproducing the experiments in the paper 

### Preprocessing data: generating summaries and tags 

Generate summaries of user data from generation survey:
```bash
python generate_scripts/generate_summaries.py --ignore_rating_questions
```

Generate feature representations of users from generation survey:
```bash
python generate_scripts/generate_tags.py 
```

### Empirical Validation of Discriminative Queries (Figures 1,2)

To re-run the empirical validation of the discriminative query from the paper:
```bash
python experiments/disc_query_eval.py --use_logprobs --num_threads 10 
```

To generate Figure 1:
```bash
python plots/figure01_disc_query_boxplot.py
```

To generate Figure 2:
```bash
python plots/figure02_disc_query_grid.py
```

### Empirical Validation of Generative Queries (Figures 3,4)

To re-run the empirical validation of the generative query from the paper:
```bash
python experiments/gen_query_eval_subtask_ii.py
python experiments/gen_query_eval_subtask_i.py
```

To generate the data displayed in Figure 3:
```bash
python experiments/gen_query_eval_subtask_ii_analysis.py
```

To generate Figure 3 (corresponding to "subtask (ii)" experiment):
```bash
python plots/figure03_gen_query_winrate.py
```

To generate Figure 4 (corresponding to "subtask (i)" experiment):
```bash
python plots/figure04_gen_query_top20_rating.py
```

### Slate Generation and Evaluation (Figure 5)

To re-run the slate generation procedure from the paper, run the notebook `generate_slate_from_survey_data_real_survey.ipynb`. 

To re-run the baseline slate generation procedure from the paper (both the generation and validation baseline):
```bash
python generate_scripts/generate_baseline_slates.py
```

To compare our slate with the baseline slate (the data displayed in Figure 5):
```bash
python experiments/baseline_comparison.py 
```

To generate Figure 5:
```bash
python plots/plot_figure05_validation_piechart.py
```

### Demographics Analysis (Appendix C.1)

For transparency, we release the code implementing our demographics analysis, even though we do not release the demographics data of our survey participants for data privacy reasons. 

To generate Figure 6:
```bash
python plots/plot_figure06_demographics.py
```

### Rating Distributions (Appendix C.2)

To generate the figures displayed in Appendix C.2:
```bash
python plots/plot_figure07_baseline_comparison.py
```

## Further technical notes

### Dependencies

* `MinSizeKMeans` and `pulp` is only used for the generative query and can be omitted otherwise.
* `gurobipy` is only used for the matching step and can be omitted otherwise.
* The `MinSizeKMeans` we use is a fork of [this implementation by Behrouz-Babaki](https://github.com/Behrouz-Babaki/MinSizeKmeans), with a slight modification to allow for fixing the seed when clustering. ([link to fork](https://github.com/sara-fish/MinSizeKmeans), [link to original](https://github.com/Behrouz-Babaki/MinSizeKmeans))