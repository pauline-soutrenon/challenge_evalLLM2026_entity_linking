import requests  # type: ignore
from typing import Dict, Tuple, List
from utils.common import setup_logger

logger = setup_logger(
    name="mesh",
    log_file="logs/pipeline.log"
)


def construct_mesh_parameters(term_to_search: str, mesh_config: Dict) -> Dict:
    """Construct MeSH parameters to send query

    Args:
        term_to_search (str): term to search
        mesh_config (Dict): config containing db and return mode

    Returns:
        Dict: MeSH parameters
    """
    db = mesh_config["db"]
    return_mode = mesh_config["return_mode"]
    retmax = mesh_config["retmax"]
    params = {
        "db": db,
        "term": term_to_search,
        "retmode": return_mode,
        "retmax": retmax
    }
    return params


def search_in_mesh(url: str, params: Dict) -> Dict:
    """Search in MeSH

    Args:
        url (str): MeSH url
        params (Dict): MeSH parameters

    Returns:
        Dict: MeSH results
    """
    r = requests.get(url, params=params)
    mesh_results = r.json()
    logger.debug(f"\t{len(mesh_results['esearchresult'].get('idlist', []))} results received")
    if len(mesh_results['esearchresult'].get('idlist', [])) == 0:
        return []
    return mesh_results


def get_mesh_summary(mesh_uids: List, summary_url: str) -> Dict:
    """Get MeSH summary result

    Args:
        mesh_uids (List): MeSH uids
        summary_url (str): summary url

    Returns:
        Dict: summary results
    """
    summary_results = requests.get(summary_url, params={
        "db": "mesh",
        "id": ",".join(mesh_uids),
        "retmode": "json"
    }).json()
    # logger.warning(summary_results)
    return summary_results


def format_mesh_results(summary_results: Dict) -> List[Tuple]:
    """Format MeSH results as a List of Tuples

    Args:
        summary_results (Dict): MeSH summary results

    Returns:
        List[Tuple]: MeSH summary formatted results
    """
    formatted_mesh_results = []
    for key, value in summary_results["result"].items():
        if key != "uids":
            formatted_mesh_results.append((value["ds_meshui"], value["ds_meshterms"]))
    return formatted_mesh_results


def get_mesh_full_fetch(mesh_uid: int, fetch_url: str, return_mode: str, db: str) -> str:
    """
    Retrieve full MeSH record for a given MeSH UID

    Args:
        mesh_uid (int): MeSH unique identifier to fetch detailed information for
        fetch_url (str): base URL of the MeSH fetch service
        return_mode (str): response format (e.g., "json", "xml")
        db (str): database name to query (usually "mesh")

    Returns:
        str: raw response content from the MeSH fetch API
    """

    full_fetch_results = requests.get(fetch_url, params={
        "db": db,
        "id": ",".join(str(mesh_uid)),
        "retmode": return_mode
    }).text
    return full_fetch_results


def handle_mesh(term_to_search: str, config: dict) -> List[Tuple]:
    """MeSH handler

    Args:
        term_to_search (str): term to search
        config (dict): MeSH config

    Returns:
        List[Tuple]: MeSH results
    """
    url = config["mesh"]["url"]
    params = construct_mesh_parameters(term_to_search, config["mesh"])

    # 1. search
    results = search_in_mesh(url, params)
    if results:
        mesh_uids = results["esearchresult"]["idlist"]

        # 2. summary
        summary_results = get_mesh_summary(mesh_uids, config["mesh"]["summary_url"])

        # 3. format results
        formatted_mesh_results = format_mesh_results(summary_results)

        logger.debug("\tFormatting completed successfully")
        logger.debug(f"\tCandidates: {formatted_mesh_results}")
    else:
        formatted_mesh_results = []

    # 4. full fetch (optionnal)
    # get_mesh_full_fetch(mesh_uids[:1], config["mesh"]["fetch_url"], config["mesh"]["return_mode"], config["mesh"]["db"])

    return formatted_mesh_results
