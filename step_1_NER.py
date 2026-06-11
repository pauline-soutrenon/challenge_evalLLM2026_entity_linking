import os
import re
import uuid
import spacy  # type: ignore
from spacy.language import Language  # type: ignore
import pandas as pd  # type: ignore
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple
from gliner2.inference.engine import GLiNER2  # type: ignore
from utils.common import load_configuration_file, setup_logger
from tqdm.auto import tqdm  # type: ignore
tqdm.pandas()


logger = setup_logger(
    name="step_1_NER",
    log_file="logs/pipeline.log"
)


def split_sentences(text: str) -> List[str]:
    """
    Split text into sentences using basic punctuation rules
    Sentences are split on punctuation followed by whitespace (e.g., '.', '!', '?')

    Args:
        text (str): input text to split into sentences

    Returns:
        List[str]: list of sentences
    """
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]


def count_tokens(nlp: Language, text: str) -> int:
    """
    Count tokens using spaCy (not spaces or punctuation)

    Args:
        text (str): text to count tokens from

    Returns:
        int: number of tokens
    """
    doc = nlp(text)
    return len([token for token in doc if not token.is_punct and not token.is_space])


def split_text(nlp: Language, text: str, max_tokens_per_part: int) -> List[Tuple[str, int]]:
    """
    Split a long text into smaller parts based on a maximum token limit, ensuring that each part ends at sentence boundaries to preserve semantic coherence

    Args:
        text (str): input text to split
        max_tokens_per_part (int, optional): maximum number of tokens allowed per text part, defaults to 1500

    Returns:
        List[Tuple[str, int]]: list of tuples, where each tuple contains:
            - text part (str) that respects the token limit
            - The tokens length of that text part
    """
    sentences = split_sentences(text)

    text_parts = []
    current_text_part = ""

    for sentence in sentences:
        test_text = current_text_part + " " + sentence if current_text_part else sentence
        token_count = count_tokens(nlp, test_text)

        if token_count <= max_tokens_per_part:
            current_text_part = test_text
        else:
            # Finalize current part and store its token count
            if current_text_part:
                text_parts.append((current_text_part, count_tokens(nlp, current_text_part)))
            current_text_part = sentence

    if current_text_part:
        text_parts.append((current_text_part, count_tokens(nlp, current_text_part)))

    return text_parts


def format_gliner_results(result: Dict, expected_labels_mapping: Dict) -> List[Dict]:
    """
    Transform the GLiNER output into the format for evaluation

    Args:
        result (Dict): GLiner output format taken as input
        expected_labels_mapping (Dict): label to be used for evaluation

    Returns:
        List[Dict]: list of dictionnaries of entities
    """
    predicted_entities = []
    entities_type = result.get("entities", {})
    for label, entities in entities_type.items():
        for entity in entities:
            new_entity = {
                "start": [
                    entity["start"]
                ],
                "end": [
                    entity["end"]
                ],
                "id": str(uuid.uuid4()),
                "text": entity["text"],
                "id_kb": "",
                "source": "",
                "label": expected_labels_mapping[label],
                "confidence": entity["confidence"]
            }
            if new_entity["label"] == "LOCATION":
                source = "GeoNames"
            else:
                source = "MeSH"
            new_entity["source"] = source
            predicted_entities.append(new_entity)
    return predicted_entities


def extract_entities(nlp: Language, text: str, extractor: GLiNER2, labels: Dict, expected_labels_mapping: Dict, token_nb: int, max_tokens_per_part: int, model_token_limit: int) -> List[Dict]:
    """
    Extract Named Entities for a text with GLiNER2 model

    Args:
        nlp (Language): SpaCy model
        text (str): input text for NER
        extractor (GLiNER2Engine): GLiNER2 model
        labels (Dict): labels for NER
        expected_labels_mapping (Dict) : label to be used for evaluation
        token_nb (int): number of token in the text input
        model_token_limit (int, optional): Maximum of token per inference for the NER model. Defaults to 2048.
        max_tokens_per_part (int, optional): maximum number of tokens allowed per text part, defaults to 1500

    Returns:
        List[Dict]: list of detected entities
    """
    if token_nb <= model_token_limit:
        logger.info("\tText is under model tokens limit.")
        # Extract entities in one line
        result = extractor.extract_entities(text, labels, include_confidence=True, include_spans=True)

        # search mentions of same entity and add it if doesn't match with existing offsets
        filtered_entities: Dict[str, List[Dict]] = {}
        seen_spans = set()
        entities_type = result.get("entities", {})
        for label, entities in entities_type.items():
            if label not in filtered_entities:
                filtered_entities[label] = []
            for entity in entities:
                spans = find_all_occurrences(text, entity["text"])
                for start, end in spans:
                    span = (start, end)
                    if span not in seen_spans:
                        seen_spans.add(span)
                        filtered_entities[label].append({
                            "text": entity["text"],
                            "start": start,
                            "end": end,
                            "label": label, 
                            "confidence": entity.get("confidence", None)
                        })
        reviewed_result = {"entities": filtered_entities }

        return format_gliner_results(reviewed_result, expected_labels_mapping)
    
    logger.info("\tText is above model tokens limit and will be split.")
    splitted_text = split_text(nlp, text, max_tokens_per_part)
    logger.info("\tText succesfully split.")
    i = 0
    for text, _ in splitted_text:
        chunk_result = extractor.extract_entities(text, labels, include_confidence=True, include_spans=True)
        formatted_chunk_result = format_gliner_results(chunk_result, expected_labels_mapping)
        if i == 0:
            nb_char = len(text)
            predicted_entities = formatted_chunk_result
        else:
            for elt in formatted_chunk_result:
                elt["start"] = elt["start"][0] + nb_char
                elt["end"] = elt["end"][0] + nb_char
            nb_char += len(text)
            predicted_entities.extend(formatted_chunk_result)
        i += 1
    return predicted_entities


def find_all_occurrences(text: str, entity_text: str) -> List[Tuple[int, int]]:
    """
    Find all occurrences of pattern in a text and return list of offsets

    Args:
        text (str): input text
        entity_text (str): entity to be found in the text

    Returns:
        List[Tuple[int, int]]: list of offsets
    """
    pattern = r'\b{}\b'.format(re.escape(entity_text))
    return [(m.start(), m.end()) for m in re.finditer(pattern, text)]


def main(config: Dict):
    """
    Named Entity Recognition (NER) with GLiNER2

    Args:
        config (Dict): Python dict containing config_disambig options
    """
    # Load models (GLiNER and spaCy) once, use everywhere
    extractor = GLiNER2.from_pretrained(config["ner_model"], device=config["device"])
    nlp = spacy.load(config["spacy_model"])

    # Create output folder if not exists
    Path(config["output_path"]).mkdir(parents=True, exist_ok=True)
    # Get timestamp to save output file
    timestamp = datetime.today().strftime('%Y%m%d%H%M%S')

    # Run NER for every label version
    for label_version in config["labels_version"]:
        # Get configuration parameters
        labels = config["labels"][label_version]
        expected_labels_mapping = config["expected_labels_mapping"][label_version]
        output_json = config["output_json"].replace("{DATE}", str(timestamp)).replace("{LABELS_VERSION}", str(label_version))

        # Load json into dataframe
        df = pd.read_json(config["input_file"])

        # Count tokens
        df["token_length"] = df["text"].apply(lambda text: count_tokens(nlp, text))
        logger.info("\tTokens succesfully count.")

        # Do NER
        df["entities"] = df.progress_apply(lambda row: extract_entities(nlp, row["text"], extractor, labels, expected_labels_mapping, row["token_length"], config["max_tokens_per_part"], config["model_token_limit"]), axis=1)
        logger.info("\tGLiNER2 process executed successfully.")

        # Save to json
        df.to_json(os.path.join(config["output_path"], output_json), orient="records", indent=4, force_ascii=False)
        logger.info(f"\t✅ Results saved in {os.path.join(config['output_path'], output_json)}")


if __name__ == "__main__":
    logger.info("### START STEP 1: NER ###")
    NER_config = load_configuration_file("config/config_NER.yml")
    logger.info(f"\tConfiguration: {NER_config}")
    main(NER_config)
    logger.info("### END STEP 1: NER ###")
