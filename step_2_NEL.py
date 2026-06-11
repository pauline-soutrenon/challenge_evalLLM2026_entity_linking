import os
import time
import requests  # type: ignore
import pandas as pd  # type: ignore
from tqdm import tqdm  # type: ignore
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter  # type: ignore
from services.wikipedia import get_wikipedia_info
from request_services import main as call_services
from utils.common import load_configuration_file, setup_logger, extract_label_version

tqdm.pandas()

logger = setup_logger(
    name="step_2_NEL",
    log_file="logs/pipeline.log"
)

# reusable HTTP session for wikipedia search
session = requests.Session()
session.headers.update({
    "User-Agent": "MyApp/1.0 (contact: you@example.com)"
})
retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
)
adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("https://", adapter)
session.mount("http://", adapter)

# Cache if already searched
already_process: Dict[tuple[str, str], List] = {}


def process_entities(entities: List[Dict], service_config: Dict) -> List[Dict]:
    """
    Process a list of entities and enrich each with candidate information.
    This function iterates over a list of entity dictionaries and applies
    `find_entity_candidates` to each one using the provided service configuration.

    Args:
        entities (List[Dict]): list of entity dictionaries to process, each dictionary represents an entity that requires candidate lookup
        service_config (Dict): configuration dictionary  (e.g., API settings, model configuration, etc.)

    Returns:
        List[Dict]:
            list of processed entity dictionaries
    """
    if not isinstance(entities, list):
        return entities
    logger.info(f"\t{len(entities)} entities to search")
    return [find_entity_candidates(entity, service_config) for entity in entities]


def find_entity_candidates(entity: Dict, service_config: Dict) -> Dict:
    """
    Search candidates for an entity using the appropriate API:
    - LOCATION entities are searched in GeoNames
    - All other entity types are searched in MeSH

    Args:
        entity (Dict): entity dictionary containing at least:
            - "text": entity mention
            - "label": entity label
        service_configuration (Dict)

    Returns:
        Dict: enriched entity with candidates
    """
    term_to_search = entity.get("text", "")
    label = entity.get("label", "")

    config = service_config.get(label, service_config["DEFAULT"])

    service_name = config["service"]
    candidate_key = config["candidate_key"]

    # Cache key based on label + mention
    cache_key = (label, term_to_search)

    # Use cache if already searched
    if cache_key in already_process:
        logger.debug(f"{cache_key} already searched")
        entity[candidate_key] = already_process[cache_key]
        return entity

    # API call
    # Mesh : recompute with HeTOP
    results, source = search_entity(service_name, term_to_search)

    # Cache results (including empty)
    already_process[cache_key] = results

    if results:
        # Update entity
        entity[candidate_key] = results
        # Add metadata
        entity["metadata_candidates_found_from"] = source

    return entity


def search_entity(service_name: str, term_to_search: str) -> Tuple[List, Optional[str]]:
    """
    Try direct search first, then retry with the English Wikipedia title.

    Args:
        service_name (str): geonames or mesh
        term_to_search (str): entity mention

    Returns:
        Tuple[List, Optional[str]]: results, source: geonames, mesh or wikipedia
    """
    # Direct search
    if service_name == "geonames":
        time.sleep(0.2)
    elif service_name == "mesh":
        service_name = "hetop"
    
    results = call_services(service_name, term_to_search)
    if results:
        return results, service_name

    # Wikipedia fallback
    logger.info("\tWikipedia fallback")
    wiki_results = get_wikipedia_info(session, term_to_search)
    english_title = wiki_results.get("english_title")

    if not english_title:
        return [], None
    
    elif service_name == "hetop":
        service_name = "mesh"

    results = call_services(service_name, english_title)

    if results:
        return results, "wikipedia"

    return [], None


def main(config: Dict):
    """
    Run the Named Entity Linking (NEL) step over a directory of NER outputs.
    This function processes all JSON files in the input NER directory, applies entity resolution and writes both temporary checkpoint files and final output.

    Args:
        config (Dict): configuration dictionary containing pipeline parameters., expected keys:
            - "NEL_output_path" (str): final output directory
            - "NEL_tmp_output_path" (str): temporary checkpoint directory
            - "NER_path" (str): input directory containing NER JSON files
            - "NEL_output_json" (str): output filename template with placeholders
            - "service_config" (Dict): configuration passed to entity processing
            - "batch_save" (int): frequency in rows (documents) for checkpoint saving

    Returns:
        None
    """
    # Create output folder if not exists
    Path(config["NEL_output_path"]).mkdir(parents=True, exist_ok=True)
    Path(config["NEL_tmp_output_path"]).mkdir(parents=True, exist_ok=True)
    # Get timestamp to save output file
    timestamp = datetime.today().strftime('%Y%m%d%H%M%S')

    service_config = config["service_config"]
    batch_save = config["batch_save"]
    global_idx = 0

    files_to_process = sorted(os.listdir(config["NER_path"]))
    for file_to_process in files_to_process:
        if file_to_process.endswith(".json"):
            logger.info(f"\tProcessing file: {file_to_process}")
            # Load input file
            df = pd.read_json(os.path.join(config["NER_path"], file_to_process))

            # Extract label version from NER filename
            label_version = extract_label_version(file_to_process)

            # Prepare tmp output file (batch save)
            output_tmp_file = os.path.join(
                config["NEL_tmp_output_path"],
                config["NEL_output_json"].replace("{DATE}", str(timestamp))
                                        .replace("{LABELS_VERSION}", str(label_version))
                                        .replace(".json", "_tmp.json")
            )

            # Process entities
            for _, row in tqdm(df.iterrows(), total=len(df), desc=file_to_process):
                df.at[_, "entities"] = process_entities(row["entities"], service_config=service_config)
                global_idx += 1
                if global_idx % batch_save == 0:
                    df.to_json(output_tmp_file, orient="records", indent=4, force_ascii=False)
                    logger.debug(f"\tCheckpoint saved in {output_tmp_file}")

            # Save data to json file
            output_file = os.path.join(config["NEL_output_path"], config["NEL_output_json"].replace("{DATE}", str(timestamp)).replace("{LABELS_VERSION}", str(label_version)))
            df.to_json(output_file, orient="records", indent=4, force_ascii=False)
            logger.info(f"\t✅ Results saved in {output_file}")


if __name__ == "__main__":
    logger.info("### START STEP 2: NEL ###")
    config = load_configuration_file("config/config_NEL.yml")
    logger.info(f"\tConfiguration: {config}")
    main(config)
    logger.info("### END STEP 2: NEL ###")
