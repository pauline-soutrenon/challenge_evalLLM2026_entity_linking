import os
import time
import argparse
from typing import Tuple, List
from dotenv import load_dotenv
from utils.common import load_configuration_file, setup_logger
from services.geonames import handle_geonames
from services.mesh import handle_mesh
from services.hetop import handle_hetop


logger = setup_logger(
    name="request_services",
    log_file="logs/pipeline.log"
)

HETOP_CALL_COUNT = 0


def main(service: str, term_to_search: str) -> List[Tuple]:
    """Request services

    Args:
        service (str): service to resquest (geonames or mesh)
        term_to_search (str): term to search in corresponding service

    Raises:
        ValueError: Service doesn't exists

    Returns:
        List[Tuple]: _description_
    """
    global HETOP_CALL_COUNT
    term_to_search = term_to_search.lower()
    logger.debug(f"\tStart {service} search with '{term_to_search}'")

    # Load configuration
    config = load_configuration_file("config/config_services.yml")

    # Add credentials from .env file
    load_dotenv()
    config["geonames"]["username"] = os.getenv("GEONAMES_USERNAME")

    # Call service
    try:
        SERVICES = {
            "geonames": handle_geonames,
            "mesh": handle_mesh,
            "hetop": handle_hetop
        }

        handler = SERVICES[service]
        if service == "mesh":
            # Sleep for a configured interval to respect request rate limits
            time.sleep(config["mesh"]["time_sleep"])
        elif service == "hetop":
            HETOP_CALL_COUNT += 1
            # sleep toutes les 4 requêtes
            if HETOP_CALL_COUNT > 0 and HETOP_CALL_COUNT % 4 == 0:
                logger.info("HeTOP cooldown...")
                time.sleep(config["hetop"]["time_sleep"])

        return handler(term_to_search, config)

    except KeyError:
        raise ValueError(f"{service} doesn't exist")

    except Exception as e:
        logger.exception(f"An error occurred: {e}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search a term in a service (Geonames or MeSH)")

    parser.add_argument(
        "service",
        choices=["mesh", "geonames"],
        help="Service to use (mesh or geonames)"
    )

    parser.add_argument(
        "term_to_search",
        type=str,
        help="The term to search in the selected service"
    )

    args = parser.parse_args()

    main(args.service, args.term_to_search)
