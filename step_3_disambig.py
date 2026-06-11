import os
import re
import time
import ollama
import pandas as pd  # type: ignore
from tqdm import tqdm  # type: ignore
from typing import Dict
from pathlib import Path
from datetime import datetime
from utils.common import load_configuration_file, setup_logger, extract_label_version


logger = setup_logger(
    name="step_3_disambig",
    log_file="logs/pipeline.log"
)


def get_valid_kb_id(prompt: str, model: str, candidate_ids: set[str], entity_text: str, found_id_nb: int, max_retries: int = 2):
    """
    Validate and extract the identifier returned by LLM.
    This function calls a LLM (via `fetch_answer`) with a prompt and attempts to extract a valid identifier from its response. The returned ID is validated against a provided set of candidate identifiers. Validation strategy:
    1. If the model returns an empty string or "null", retry (up to `max_retries`)
    2. If the returned string exactly matches a candidate ID, accept it
    3. Otherwise, attempt to extract identifiers using a regex pattern (e.g., "ABC123")
    4. If a valid candidate ID is found in the extracted matches, accept it
    5. If no valid ID is found, return an empty result

    Args:
        prompt (str): prompt sent to LLM
        model (str): model name
        candidate_ids (set[str]): set of valid IDs to validate against
        entity_text (str): original entity text
        found_id_nb (int): counter tracking the number of successfully validated identifiers
        max_retries (int, optional): maximum number of retries for empty or null responses (default is 2)

    Returns:
        tuple[str, int]:
            A tuple containing:
            - The validated ID (str), or an empty string if none is valid.
            - The updated `found_id_nb` counter.
    """
    pattern = re.compile(r"\w+\d+", flags=re.MULTILINE)

    for attempt in range(max_retries + 1):

        logger.info(
            f"OLLAMA call for '{entity_text}' "
            f"(attempt {attempt + 1}/{max_retries + 1})"
        )

        result = fetch_answer(prompt, model)

        # Validate type
        if not isinstance(result, str):
            logger.warning(f"Non-string output from model: {result}")
            result = ""

        result = result.strip().strip("'\"")

        # Handle "null"
        if result.lower() == "null":
            result = ""

        # empty result -> retry
        if result == "":
            logger.warning(
                f"Empty result for '{entity_text}' "
                f"(attempt {attempt + 1})"
            )

            # retry if attempts remain
            if attempt < max_retries:
                time.sleep(0.2)
                continue

            return "", found_id_nb

        # exact match
        if result in candidate_ids:
            found_id_nb += 1
            return result, found_id_nb

        # regex extraction
        matches = pattern.findall(result)

        for match in matches:
            if match in candidate_ids:
                found_id_nb += 1
                return match, found_id_nb

        # invalid non-empty result
        logger.warning(
            f"Invalid non-empty id returned: '{result}' "
            f"for entity '{entity_text}'"
        )

        return "", found_id_nb

    return "", found_id_nb


def fetch_answer(prompt: str, model_ollama: str) -> str:
    """
    Request a model with ollama and return its answer

    Args:
        prompt (str): prompt which will be passed to the model
        model_ollama (str): name of the ollama model used

    Returns:
        str: return the model answer
    """
    try:
        logger.debug("\tSend Ollama request")

        response = ollama.chat(
            model=model_ollama,
            messages=[{"role": "user", "content": prompt}],
        )

        logger.debug("\tOllama request done")

        content = response.message.content
        return content if content is not None else ""

    except Exception as e:
        if getattr(e, "status_code", None) == 404:
            logger.error(
                f"Model '{model_ollama}' not found in ollama. "
                f"Please pull it with 'ollama pull {model_ollama}'."
            )
        return ""


def main(config: Dict):
    """
    Choose a candidate between all the candidates for each entity.

    Args:
        config (Dict): dict containing disambig options
    """
    # Create output folders if not exists
    Path(config["disambig_output_path"]).mkdir(parents=True, exist_ok=True)
    Path(config["disambig_tmp_output_path"]).mkdir(parents=True, exist_ok=True)
    # Get timestamp to save output file
    timestamp = datetime.today().strftime('%Y%m%d%H%M%S')

    global_idx = 0
    batch_save = config["batch_save"]

    # Parse files
    files_to_process = sorted(os.listdir(config["NEL_path"]))
    for file_to_process in files_to_process:
        if file_to_process.endswith(".json"):
            # Extract label version from NEL filename
            label_version = extract_label_version(file_to_process)
            # Get output json filename
            output_json = config["disambig_output_json"].replace("{DATE}", str(timestamp)).replace("{LABELS_VERSION}", str(label_version))
            # Save data to json file
            output_file = os.path.join(config["disambig_output_path"], output_json)
            output_tmp_file = os.path.join(config["disambig_tmp_output_path"], output_json.replace(".json", "_tmp.json"))

            logger.info(f"\tProcessing file: {file_to_process}")
            # Load input file
            df = pd.read_json(os.path.join(config["NEL_path"], file_to_process))

            no_candidates = 0
            single_candidate = 0
            ollama_calls = 0
            entities_nb = 0
            to_search_nb = 0
            found_id_nb = 0
            
            for _, row in tqdm(df.iterrows(), total=len(df), desc=file_to_process):
                original_text = str(row.get("text", ""))
                entities = row.get("entities", [])

                # Log number of entities to disambiguate
                entities_to_disambiguate = [
                    entity for entity in entities
                    if (
                        (entity.get("source", "").lower() + "_candidates") in entity
                        and len(entity[entity["source"].lower() + "_candidates"]) > 1
                    )
                ]
                logger.info(f"\t{len(entities_to_disambiguate)}/{len(entities)} entities to disambiguate")

                # Parse entities
                for entity in entities:
                    global_idx += 1
                    entities_nb += 1

                    # Get source variable (geonames_candidates et mesh_candidates)
                    if entity["label"] == "LOCATION":
                        source = "GeoNames"
                    else:
                        source = "MeSH"
                    entity["source"] = source

                    # Handle cases depending on candidates variable
                    candidates_var = entity["source"].lower() + "_candidates"
                    # If no candidates: id_kb = ""
                    if candidates_var not in entity or len(entity[candidates_var]) == 0:
                        no_candidates += 1
                        entity["id_kb"] = ""
                    # If only one candidate
                    elif len(entity[candidates_var]) == 1:
                        single_candidate += 1
                        entity["id_kb"] = str(entity[candidates_var][0][0]).strip()
                    # If several candidates
                    else:
                        ollama_calls += 1
                        prompt = config["prompt"].replace("{TEXT}", original_text).replace("{ENTITY}", entity["text"]).replace("{CANDIDATES}", str(entity[candidates_var]))
                        result = fetch_answer(prompt, config["ollama_model"])

                        # Check type of LLM answer
                        if not isinstance(result, str):
                            logger.warning(f"Non-string output from model: {str(result)}")
                            result = ""

                        # Remove trailing spaces
                        result = result.strip()

                        # Handle null case
                        if result.lower() == "null":
                            result = ""

                        # Validate returned ID from LLM against candidate IDs
                        candidate_ids = {
                            str(c[0]).strip()
                            for c in entity[candidates_var]
                        }
                        pattern = re.compile(r"\w+\d+", flags=re.MULTILINE)
                        if result:
                            if result not in candidate_ids:
                                if match := pattern.finditer(result):
                                    if match in candidate_ids:
                                        result = match
                                else:
                                    logger.warning(f"Invalid id returned: {result} for entity '{entity['text']}'")
                                    result = ""
                        
                        entity["id_kb"] = result

                    # Handle entities with candidates and empty id_kb
                    candidates = entity.get(f"{source.lower()}_candidates", [])
                    id_kb = entity["id_kb"]
                    entity_text = entity["text"]
                    if candidates and id_kb == "":
                        to_search_nb += 1
                        prompt = config["prompt"].format(
                            TEXT=original_text,
                            ENTITY=entity["text"],
                            CANDIDATES=candidates
                        )
                        candidate_ids = {
                            str(c[0]).strip()
                            for c in candidates
                        }
                        logger.info(f"Retry path triggered for '{entity_text}' with candidates and empty id_kb")
                        result, found_id_nb = get_valid_kb_id(prompt, config["ollama_model"], candidate_ids, entity["text"], found_id_nb, config["max_retries"])
                        entity["id_kb"] = result
                    
                    if global_idx % batch_save == 0:
                        df.to_json(output_tmp_file, orient="records", indent=4, force_ascii=False)
                        logger.debug(f"\tCheckpoint saved in {output_file}")

            logger.info(
                f"\n\tStats:"
                f"\n\t\tTotal number of entities: {entities_nb}"
                f"\n\t\tNo candidates: {no_candidates}"
                f"\n\t\tSingle candidate: {single_candidate}"
                f"\n\t\tOllama requests: {ollama_calls}"
                f"\n\t\tEmpty id_kb with candidates:"
                f"\n\t\t\t{to_search_nb} searched entities with candidates but no id_kb"
                f"\n\t\t\t{found_id_nb} entities have now an id_kb"
            )
            
            df.to_json(output_file, orient="records", indent=4, force_ascii=False)
            logger.info(f"\tResults saved in {output_file}")

if __name__ == "__main__":
    logger.info("### START STEP 3: DISAMBIGUATION ###")
    config = load_configuration_file("config/config_disambig.yml")
    logger.info(f"\tConfiguration: {config}")
    main(config)
    logger.info("### END STEP 3: DISAMBIGUATION ###")
