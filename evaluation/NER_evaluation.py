import os
import pandas as pd  # type: ignore
from datetime import datetime
from typing import Dict, Tuple, List, Any
from utils.common import load_configuration_file, setup_logger

logger = setup_logger(
    name="NER_evaluation",
    log_file="logs/NER_evaluation.log"
)


def load_json(path_to_file: str) -> pd.DataFrame:
    """
    Load json files

    Args:
        path_to_file (str): path to file

    Returns:
        pd.DataFrame: pandas dataframe of the json files
    """
    df = pd.read_json(path_to_file)
    logger.info(f"Load {path_to_file}")
    return df


def format_entities_for_evaluation(row: List) -> List:
    """
    Format panda dataframe row into python list

    Args:
        row (List): panda dataframe row

    Returns:
        List: entity list
    """
    doc_entities = []
    for entity in row:
        new_entity = [entity["text"], entity["label"], entity["start"][0], entity["end"][0]]
        doc_entities.append(tuple(new_entity))
    return doc_entities


def parse_entities(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse and transform raw entity annotations into an evaluation format.

    Args:
        df (pd.DataFrame): input DataFrame containing an "entities" column, where each row includes raw entity annotations.

    Returns:
        pd.DataFrame: updated DataFrame with an additional "entities_evaluation" column containing formatted entities.
    """
    df["entities_evaluation"] = df["entities"].apply(lambda row: format_entities_for_evaluation(row))
    return df


def compute_tp_fp_fn(tp: int, fp: int, fn: int, gold_entities : pd.DataFrame, pred_entities:pd.DataFrame) -> Tuple[int, int, int]:
    """
    Count true positive, false positive and false negative in gold and pred dataframe

    Args:
        tp (int): number of true positive
        fp (int): number of false positive
        fn (int): number of false negative
        gold_entities (pd.DataFrame): dataframe of entities to predict
        pred_entities (pd.DataFrame): dataframe of predicted entities

    Returns:
        Tuple[int, int, int]: tuple of true positive, false positive and false negative
    """
    gold_set = set(gold_entities)
    pred_set = set(pred_entities)
    tp += len(gold_set.intersection(pred_set))      # ou on peut utiliser "&"
    fp += len(pred_set.difference(gold_set))        # prédite en trop | ou on peut utilser '-'
    fn += len(gold_set.difference(pred_set))        # manqués | ou on peut utilser '-'
    return tp, fp, fn


def calculate_scores(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """
    Calculate precision, recall and f1 measures

    Args:
        tp (int): number of true positive
        fp (int): number of false positive
        fn (int): number of false negative

    Returns:
        Tuple[float, float, float]: tuple of precision, recall and f1 measures
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, f1


def evaluate_entities_global(df_gold: pd.DataFrame, df_pred: pd.DataFrame, file_to_evaluate: str) -> Dict:
    """
    Evaluate global metrics of the document

    Args:
        df_gold (pd.DataFrame): dataframe of entities to predict
        df_pred (pd.DataFrame): dataframe of predicted entities
        file_to_evaluate (str): name of the file to evaluate

    Returns:
        Dict: dictionary of entities
    """
    logger.info("Step 1: global evaluation")
    tp = 0
    fp = 0
    fn = 0

    for gold_doc, pred_doc in zip(df_gold["entities_evaluation"].tolist(), df_pred["entities_evaluation"].tolist()):
        tp, fp, fn = compute_tp_fp_fn(tp, fp, fn, gold_doc, pred_doc)

    precision, recall, f1 = calculate_scores(tp, fp, fn)

    results = {"Nom": file_to_evaluate, "Precision": round(precision, 2), "Rappel": round(recall, 2), "F1": round(f1, 2)}
    return results


def evaluate_entities_label(df_gold: pd.DataFrame, df_pred: pd.DataFrame, file_to_evaluate: str, labels: List) -> List[Dict]:
    """
    Evaluate metrics of the document per label

    Args:
        df_gold (pd.DataFrame): dataframe of entities to predict
        df_pred (pd.DataFrame): dataframe of predicted entities
        file_to_evaluate (str): name of the file to evaluate
        labels (List): list of labels

    Returns:
        List[Dict]: list of dictionary of entities
    """
    logger.info("Step 2: evaluation per label")
    results = []

    # Dict[str, Any] so MyPy doesn't yell!
    row: Dict[str, Any] = {"Nom": file_to_evaluate}
    for label in labels:
        gold_entities = []
        pred_entities = []
        for gold_doc in df_gold["entities_evaluation"].tolist():
            for entity in gold_doc:
                if entity[1] == label:
                    gold_entities.append(entity)
        for pred_doc in df_pred["entities_evaluation"].tolist():
            for entity in pred_doc:
                if entity[1] == label:
                    pred_entities.append(entity)

        tp = 0
        fp = 0
        fn = 0
        tp, fp, fn = compute_tp_fp_fn(tp, fp, fn, gold_entities, pred_entities)
        precision, recall, f1 = calculate_scores(tp, fp, fn)

        row[f"{label}_Precision"] = round(precision, 2)
        row[f"{label}_Rappel"] = round(recall, 2)
        row[f"{label}_F1"] = round(f1, 2)
    results.append(row)
    return results


def main(gold_file_path: str, pred_file_path: str, path_to_xlsx: str, labels: List):
    """
    Evaluate global and per label metrics for each document and save them in a xlsx file

    Args:
        gold_file_path (str): gold file path
        pred_file_path (str): pred file path
        path_to_xlsx (str): path to save the xlsx file
        labels (List): list of labels
    """
    logger.info("### NER EVALUATION STARTS ###")

    files_to_evaluate = sorted(os.listdir(pred_file_path))
    global_results = []
    label_results = []

    for file_to_evaluate in files_to_evaluate:
        if file_to_evaluate.lower().endswith(".json"):
            logger.info("----------")
            # load and parse gold and predictions data
            df_gold = parse_entities(load_json(gold_file_path))
            df_pred = parse_entities(load_json(os.path.join(pred_file_path, file_to_evaluate)))

            # global evaluation
            result_global = evaluate_entities_global(df_gold, df_pred, file_to_evaluate)
            global_results.append(result_global)

            # evaluation per label
            result_label = evaluate_entities_label(df_gold, df_pred, file_to_evaluate, labels)
            label_results.extend(result_label)

    save_to_excel_file(global_results, label_results, path_to_xlsx)


def save_to_excel_file(global_results: List, label_results: List, path_to_xlsx: str) -> None:
    """
    Save results to xlsx file

    Args:
        global_results (List): list of metrics
        label_results (List): 
        path_to_xlsx (str): path to save the xlsx file
    """
    df_global = pd.DataFrame(global_results)
    df_label = pd.DataFrame(label_results)

    with pd.ExcelWriter(path_to_xlsx, engine="xlsxwriter") as writer:
        # global sheet
        df_global.to_excel(writer, sheet_name="global", index=False)
        # one sheet per label
        df_label.to_excel(writer, sheet_name="labels", index=False)

    logger.info("----------")
    logger.info(f"Results saved in {path_to_xlsx}")


if __name__ == "__main__":
    config = load_configuration_file("config/config_evaluation.yml")
    config2 = load_configuration_file("config/config_NER.yml")
    labels = config2["labels"]
    main(
        config["NER"]["evaluation"]["gold_file_path"],
        config["NER"]["evaluation"]["pred_file_path"],
        config["NER"]["evaluation"]["path_to_xlsx"].replace("{DATE}", datetime.today().strftime("%d-%m-%y_%H-%M-%S")),
        labels[1].keys()
    )
