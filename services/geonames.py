import requests  # type: ignore
from typing import Dict, Tuple, List
from utils.common import setup_logger

logger = setup_logger(
    name="geonames",
    log_file="logs/pipeline.log"
)


def construct_geonames_parameters(term_to_search: str, geonames_config: Dict) -> Dict:
    """Construct GeoNames parameters to send query

    Args:
        term_to_search (str): term to search
        geonames_config (Dict): config containing max_rows and username

    Returns:
        Dict: GeoNames parameters
    """
    max_rows = geonames_config["max_rows"]
    username = geonames_config["username"]

    if max_rows == 0:
        params = {
            "q": term_to_search,
            "username": username
        }
    else:
        params = {
            "q": term_to_search,
            "maxRows": max_rows,
            "username": username
        }
    return params


def search_in_geonames(url: str, params: Dict) -> Dict:
    """Search in GeoNames

    Args:
        url (str): GeoNames url
        params (Dict): Geonames parameters

    Raises:
        Exception: GeoNames API error
        Exception: Timeout
        Exception: Connection error
        Exception: HTTP error
        Exception: Request error
        Exception: Invalid answer

    Returns:
        Dict: GeoNames results
    """
    try:
        # Send an HTTP GET request to the GeoNames API
        response = requests.get(url, params=params)
        # Check if the HTTP request returned an error status code (if an error occurred, it raises an exception)
        response.raise_for_status()
        # Parse the response body as JSON
        geonames_results = response.json()
        # Raise an exception with the error message returned by the GeoNames API
        if "status" in geonames_results:
            logger.error(f"GeoNames API returned an error: {geonames_results['status']}")
            raise Exception(f"GeoNames API error: {geonames_results['status']}")
        logger.debug(f"\t{len(geonames_results.get('geonames', []))} results received")
        return geonames_results

    except requests.exceptions.Timeout:
        logger.error("Timeout while calling GeoNames API")
        raise Exception("Timeout : GeoNames did not respond")
    except requests.exceptions.ConnectionError:
        logger.error("Connection error while calling GeoNames API")
        raise Exception("Connection error : unable to reach GeoNames")
    except requests.exceptions.HTTPError as e:
        logger.error(f"HTTP error: {e}")
        raise Exception(f"HTTP error : {e}")
    except requests.exceptions.RequestException as e:
        logger.error(f"Request error: {e}")
        raise Exception(f"Request error : {e}")
    except ValueError:
        logger.error("Invalid JSON response from GeoNames API")
        raise Exception("Invalid answer")


def format_geonames_results(geonames_results: Dict) -> List[Tuple]:
    """Format GeoNames results as a List of Tuples

    Args:
        geonames_results (Dict): GeoNames results

    Returns:
        List[Tuple]: formatted GeoNames results
    """
    formatted_geonames_results = []
    for place in geonames_results["geonames"]:
        geoname_id = place.get("geonameId", "")
        place_name = place.get("name", "")
        country_name = place.get("countryName", "")
        formatted_geonames_results.append((geoname_id, place_name, country_name))
    return formatted_geonames_results


def handle_geonames(term_to_search: str, config: dict) -> List[Tuple]:
    """GeoNames handler

    Args:
        term_to_search (str): term to search
        config (dict): GeoNames config

    Returns:
        List[Tuple]: GeoNames results
    """
    url = config["geonames"]["url"]
    params = construct_geonames_parameters(term_to_search, config["geonames"])

    geonames_results = search_in_geonames(url, params)
    formatted_geonames_results = format_geonames_results(geonames_results)

    logger.debug("\tFormatting completed successfully")
    logger.debug(f"\tCandidates: {formatted_geonames_results}")

    return formatted_geonames_results
