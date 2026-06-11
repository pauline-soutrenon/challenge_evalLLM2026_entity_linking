# Challenge EvalLLM 2026

## Table of Contents
- [Description](#description)
- [Prerequisites](#prerequisites)
- [Data exploration](#data-exploration)
- [Project status](#project-status)
- [Contributing](#contributing)
- [License](#license)

## Description
This repository contains our work for the [EvalLLM2026 challenge](https://evalllm2026.sciencesconf.org/resource/page/id/3) about entity linking (NEL).

## Prerequisites
1. ⚠️ **Training and test datasets are not provided in the repository.** They should be manually added to the `data/` folder, in either `train_data/` or `test_data/`, as appropriate.

2. Create a conda environment or a venv:
```bash
conda create -n challenge_evalllm2026 python=3.12.9
conda activate challenge_evalllm2026
```

3. Install requirements:
```bash
pip install -r requirements.txt
```

4. To use the GeoNames API, create an account on [Geonames](https://www.geonames.org/login) (you will be limited to 1 000 requests per hour). Then create a `.env` file at root of project with following information:
```
GEONAMES_USERNAME=<your_username>
```

## Run

### Workflow
The pipeline is organized as follows:
1. **Named Entity Recognition (NER)**: entities are extracted using GLiNER
2. **Named Entity Linking (NEL)**:
    - For LOCATION entities:
        - Perform a GeoNames search using the French name
        - If no result is found, query Wikipedia to retrieve the English translation
        - Search GeoNames again using the English name
    - For other entity types:
        - Perform a HeTOP search using the French name
        - If no result is found, query Wikipedia to retrieve the English translation
        - Query the MeSH API using the English name
    - A list of candidates is generated for each entity
3. **Disambiguation**: a LLM (Ollama model) is used to select the most relevant candidate for each entity
4. **Post-processing**: temporary fields added during the NEL step
5. **Evaluation**:
    - NER evaluation:
        - The evaluation script generates an Excel file with overall and per-label metrics (precision, recall, F1-score)
        - A comparison script produces an Excel file with: an entity-level comparison sheet and a global statistics sheet for better analysis of NER performance
    - NEL evaluation:
        The evaluation script provided by the challenge organizers is not available.

![](documentation/pipeline_workflow_en.png)

### Data exploration
The Jupyter notebook `data_exploration/data_exploration.ipynb` can be used to generate statistics on the train and test datasets. The script will genrate plots about characters, tokens and entities distribution.

### Pipeline
To run the complete pipeline:
`python pipeline.py`

#### Step 1 : NER
All user-configurable parameters are located in the `config/config_NER.yml` file and are detailed below:
- `input_file` (str): data to process.
- `output_json` (str): json output filename.
- `output_path` (str): path to save results.
- `ner_model` (str) : model used for NER (from HuggingFace).
- `spacy_model` (str) : model used for tokenization and segmentation.
- `device` (str): "cpu" or "gpu".
- `model_token_limit` (int): maximum number of tokens in one inferance for NER model.
- `max_tokens_per_part` (int): maximum number of tokens per split text when the text exceeds the token limit.
- `labels_version` (list): version number(s) of the list of labels (from `labels` below) to use for initial NER.
- `labels` (dict): dictionnary containing different lists of labels and their id (for `labels_version` above).
- `expected_labels_mapping` (dict): dictionary to map used labels for NER to expected labels of the challenge.

#### Step 2: NEL
All user-configurable parameters are located in the `config/config_NEL.yml` file and are detailed below:
- `NER_path` (str): NER path that will be the input path of NEL step.
- `NEL_output_path` (str): NEL output path.
- `NEL_tmp_output_path` (str): NEL temporary output path (checkpoints will be saved in this folder).
- `NEL_output_json` (str): NEL json filename.
- `batch_save` (int): frequency in rows (documents) for checkpoint saving.

#### Step 3: disambiguation
All user-configurable parameters are located in the `config/config_disambig.yml` file and are detailed below:
- `NEL_path` (str): NEL path that will be the input path of disambiguation step.
- `disambig_output_path` (str): disambiguation output path.
- `disambig_tmp_output_path` (str): disambiguation temporary output path (checkpoints will be saved in this folder).
- `disambig_output_json` (str): disambiguation json filename.
- `ollama_model` (str): Ollama model to use for disambiguation.
- `prompt` (str): Prompt to send to Ollama model.
- `batch_save` (int): frequency in rows (documents) for checkpoint saving.
- `max_retries` (int): maximum number of retries for empty or null responses from the model.

#### Step 4: postprocessing
All user-configurable parameters are located in the `config/config_post_process.yml` file and are detailed below:
- `disambig_path` (str): disambiguation path that will be the input path of postprocessing step.
- `post_process_output_path` (str): postprocessing output path.
- `post_process_output_json` (str): postprocessing json filename.

#### Step 5: evaluation
All user-configurable parameters are located in the `config/config_evaluation.yml` file and are detailed below:
    - `NER`:
        - `evaluation`:
            - `gold_file_path` (str): gold filename used for reference.
            - `pred_file_path` (str): predictions path to evaluate.
            - `path_to_xlsx` (str): Excel output filename.
        - `comparison`:
            - `gold_filename` (str): gold filename used for reference.
            - `prediction_files_path` (str): predictions path to evaluate.
            - `output_excel_filename` (str): Excel output filename.
    - `NEL`:
        `gold_filename` (str): gold filename used for reference.
        `post_process_output_path` (str): output path.