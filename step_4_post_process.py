import os
import pandas as pd  # type: ignore
from tqdm import tqdm  # type: ignore
from pathlib import Path
from datetime import datetime
from typing import Dict
from utils.common import load_configuration_file, setup_logger
from step_3_disambig import extract_label_version


logger = setup_logger(
    name="step_4_post_process",
    log_file="logs/pipeline.log"
)


def main(config: Dict):
    """
    Post-processing step for Named Entity Linking (NEL) outputs.
    Cleaning entity-level metadata to produce a final, simplified output format.

    Args:
        config (Dict): configuration dictionary.
    """
    # Create output folders if not exists
    Path(config["post_process_output_path"]).mkdir(parents=True, exist_ok=True)
    # Get timestamp to save output file
    timestamp = datetime.today().strftime('%Y%m%d%H%M%S')

    # Parse files
    files_to_process = sorted(os.listdir(config["disambig_path"]))
    for file_to_process in files_to_process:
        if file_to_process.endswith(".json"):
            # Prepare output file
            label_version = extract_label_version(file_to_process)
            output_file = os.path.join(config["post_process_output_path"], config["post_process_output_json"].replace("{DATE}", str(timestamp)).replace("{LABELS_VERSION}", str(label_version)))

            # Load input file
            logger.info(f"\tProcessing file: {file_to_process}")
            df = pd.read_json(os.path.join(config["disambig_path"], file_to_process))
            
            # Do post_process
            records = df.to_dict("records")
            for row in tqdm(records, desc=file_to_process):
                for entity in row.get("entities", []):
                    source = entity["source"]
                    # Remove unecessary fields
                    entity.pop(f"{source.lower()}_candidates", None)
                    entity.pop("metadata_candidates_found_from", None)
            
            # Save file
            df.to_json(output_file, orient="records", indent=4, force_ascii=False)
            logger.info(f"\t\tResults saved in {output_file}")


if __name__ == "__main__":
    logger.info("### START STEP 4 : POST PROCESS ###")
    config = load_configuration_file("config/config_post_process.yml")
    logger.info(f"\tConfiguration: {config}")
    main(config)
    logger.info("### END STEP 4 : POST PROCESS ###")
