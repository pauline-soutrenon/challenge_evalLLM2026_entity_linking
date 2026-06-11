import os
import json
import pandas as pd  # type: ignore
from datetime import datetime
from typing import Dict, List, Any
from utils.common import load_configuration_file, setup_logger

logger = setup_logger(
    name="NER_comparison",
    log_file="logs/NER_comparison.log"
)


def load_json(json_file_path: str) -> List:
    """Load a json file.

    Args:
        json_file_path (str): path to json file.

    Returns:
        List: json data.
    """
    with open(json_file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compare_data(gold_data: List, prediction_data: List) -> pd.DataFrame:
    """Compare gold and predicted entity annotations and return a detailed comparison (true positive, label error, boundary error,
    false negative, or false positive).

    Args:
        gold_data (List): gold data (json format).
        prediction_data (List): prediction data (json format).

    Returns:
        pd.DataFrame: pd.DataFrame: dataframe where each row represents a comparison between a gold entity and a predicted entity (or lack) for a given document.

        The dataframe contains the following columns:
            - doc_id (int): index of the document.
            - text (str): text of the entity (from gold or prediction).
            - label_gold (str or None): label from the gold data, or None if missing.
            - label_pred (str or None): label from the prediction, or None if missing.
            - start_gold (int or None): start offset of the gold entity.
            - end_gold (int or None): end offset of the gold entity.
            - start_pred (int or None): start offset of the predicted entity.
            - end_pred (int or None): end offset of the predicted entity.
            - error_type (str): type of comparison result, one of:
                - "TP (ok)": exact match (span + label).
                - "LABEL": correct span, wrong label.
                - "BOUNDARY": overlapping span but different boundaries.
                - "FN (not in pred): gold entity not found in predictions.
                - "FP (not in gold): predicted entity not found in gold data.
    """
    rows = []

    for doc_id, (gold_documents, prediction_documents) in enumerate(zip(gold_data, prediction_data)):
        gold_entities = extract_entities(gold_documents)
        prediction_entities = extract_entities(prediction_documents)

        matched_prediction = set()

        for gold_entity in gold_entities:
            best_match = None
            best_overlap = 0

            for prediction_index, predicted_entity in enumerate(prediction_entities):
                overlap_score = overlap(gold_entity, predicted_entity)
                if overlap_score > best_overlap:
                    best_overlap = overlap_score
                    best_match = (prediction_index, predicted_entity)

            if best_match is None or best_overlap <= 0:
                rows.append({
                    "doc_id": doc_id,
                    "text": gold_entity["text"],
                    "label_gold": gold_entity["label"],
                    "label_pred": None,
                    "start_gold": gold_entity["start"],
                    "end_gold": gold_entity["end"],
                    "start_pred": None,
                    "end_pred": None,
                    "error_type": "FN (not in pred)"
                })
            else:
                prediction_index, predicted_entity = best_match
                matched_prediction.add(prediction_index)

                if gold_entity["start"] == predicted_entity["start"] and gold_entity["end"] == predicted_entity["end"]:
                    if gold_entity["label"] == predicted_entity["label"]:
                        error_type = "TP (ok)"
                    else:
                        error_type = "LABEL"
                else:
                    error_type = "BOUNDARY"

                rows.append({
                    "doc_id": doc_id,
                    "text": gold_entity["text"],
                    "label_gold": gold_entity["label"],
                    "label_pred": predicted_entity["label"],
                    "start_gold": gold_entity["start"],
                    "end_gold": gold_entity["end"],
                    "start_pred": predicted_entity["start"],
                    "end_pred": predicted_entity["end"],
                    "error_type": error_type
                })

        for prediction_index, predicted_entity in enumerate(prediction_entities):
            if prediction_index not in matched_prediction:
                rows.append({
                    "doc_id": doc_id,
                    "text": predicted_entity["text"],
                    "label_gold": None,
                    "label_pred": predicted_entity["label"],
                    "start_gold": None,
                    "end_gold": None,
                    "start_pred": predicted_entity["start"],
                    "end_pred": predicted_entity["end"],
                    "error_type": "FP (not in gold)"
                })

    return pd.DataFrame(rows)


def extract_entities(document: Dict[str, Any]) -> List[Dict[str, Any]]:
    """ Extract and normalize entity annotations from a document.

    Args:
        document (List): document containing entity annotations.

    Returns:
        List[Dict]: list of dictionaries, each representing an entity with:
            - start (int): start character offset of the entity.
            - end (int): end character offset of the entity.
            - label (str): entity label.
            - text (str): entity text span.
    """
    entities = []
    for ent in document.get("entities", []):
        entities.append({
            "start": ent["start"][0],
            "end": ent["end"][0],
            "label": ent["label"],
            "text": ent["text"]
        })
    return entities


def overlap(entity_1: Dict, entity_2: Dict) -> int:
    """Compute the overlap length between two entity spans.

    Args:
        entity_1 (Dict): first entity with "start" and "end" offsets.
        entity_2 (Dict): second entity with "start" and "end" offsets.

    Returns:
        int: number of overlapping characters between the two spans. A positive value indicates overlap, while zero or negative means no overlap.
    """
    return min(entity_1["end"], entity_2["end"]) - max(entity_1["start"], entity_2["start"])


def export_excel(df: pd.DataFrame, output_path: str) -> None:
    """Export comparison results to an Excel file.

    This function writes two sheets:
        - "comparison": full dataframe with entity-level comparisons.
        - "stats": global stats.

    Args:
        df (pd.DataFrame): DataFrame containing entity-level comparison results.
        output_path (str): path to the output Excel file.

    Returns:
        None
    """
    stats_counts = df["error_type"].value_counts()

    summary = {
        "nb_gold": df["label_gold"].notna().sum(),
        "nb_pred": df["label_pred"].notna().sum(),
        "TP (ok)": stats_counts.get("TP (ok)", 0),
        "FN (not in pred)": stats_counts.get("FN (not in pred)", 0),
        "FP (not in gold)": stats_counts.get("FP (not in gold)", 0),
        "LABEL": stats_counts.get("LABEL", 0),
        "BOUNDARY": stats_counts.get("BOUNDARY", 0),
    }

    summary_df = pd.DataFrame(list(summary.items()), columns=["metric", "value"])

    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        # first sheet with all data for comparion
        df.to_excel(writer, index=False, sheet_name="comparison")
        # second sheet with global stats
        summary_df.to_excel(writer, index=False, sheet_name="stats")


def main(gold_filename: str, prediction_files_path: str, output_excel_filename: str):
    # load gold data
    gold_data = load_json(gold_filename)

    # parse prediction files and compare data to gold one by one
    list_of_prediction_files = os.listdir(prediction_files_path)
    for prediction_filename in list_of_prediction_files:
        if prediction_filename.endswith(".json"):
            logger.info(f"\tCompare {os.path.join(prediction_files_path, prediction_filename)} to {gold_filename}")

            # load prediction data
            prediction_data = load_json(os.path.join(prediction_files_path, prediction_filename))

            # compare prediction to gold data
            df = compare_data(gold_data, prediction_data)

            # format output path...
            # ...remove timestamp from prediction file (to replace by actual timestamp)
            prediction_file_timestamp = prediction_filename.split("_results_")[0]
            # ...get actual timestamp
            timestamp = datetime.today().strftime("%d-%m-%y_%H-%M-%S")
            # ...replace timestamp and extension (only keep the name with "results_N")
            output_path = output_excel_filename.replace("{DATE}", timestamp).replace("_{PRED_FILENAME}", prediction_filename.replace('.json', '').replace(prediction_file_timestamp, ""))

            # export comparison data to Excel file
            export_excel(df, output_path)

            logger.info(f"\t✅ Comparison file saved in: {output_path}")


if __name__ == "__main__":
    logger.info("### START: NER COMPARISON ###")

    # load and extract configuration variables
    config = load_configuration_file("config/config_evaluation.yml")
    gold_filename = config["NER"]["comparison"]["gold_filename"]
    prediction_files_path = config["NER"]["comparison"]["prediction_files_path"]
    output_excel_filename = config["NER"]["comparison"]["output_excel_filename"]

    main(gold_filename, prediction_files_path, output_excel_filename)
