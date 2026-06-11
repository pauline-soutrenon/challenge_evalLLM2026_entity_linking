import re
import time
import random
from typing import Dict
from utils.common import setup_logger
from playwright.sync_api import sync_playwright
from playwright._impl._errors import TimeoutError

logger = setup_logger(
    name="hetop",
    log_file="logs/pipeline.log"
)

def handle_hetop(term_to_search: str, config: Dict):
    """
    Query the HeTOP website for a given search term and extract MeSH identifiers.

    This function uses Playwright to automate a headless Chromium browser session.
    It navigates to the HeTOP homepage, submits the provided search term,
    retrieves the resulting page HTML, and extracts MeSH IDs (e.g., D012345)
    using a regular expression. The function introduces small randomized delays to mimic human behavior.

    Args:
        term_to_search (str): term to search for on HeTOP
        config (Dict): configuration dictionary containing HeTOP-specific settings

    Returns:
        list:
            - If MeSH IDs are found: a list in the format: [[mesh_id, term_to_search, term_to_search]]
            - If no MeSH IDs are found: an empty list
    """
    with sync_playwright() as p:
        logger.debug("Launch browser")
        browser = p.chromium.launch(headless=True)

        logger.debug("New page")
        page = browser.new_page()

        logger.debug("Go to HeTOP homepage")
        for attempt in range(config["hetop"]["attempt"]):
            try:
                page.goto(
                    "https://www.hetop.eu/hetop/",
                    wait_until="load",
                    timeout=40000
                )
                break
            except TimeoutError:
                wait = 2 ** attempt
                logger.debug(f"Timeout, retry in {wait}s")
                time.sleep(wait)
        else:
            logger.error("HeTOP unreachable after retries")

        logger.debug("Wait for input selector")
        page.wait_for_load_state("domcontentloaded")
        page.wait_for_timeout(1000 + random.randint(500, 1500))

        logger.debug("URL:", page.url)
        logger.debug("TITLE:", page.title())
        logger.debug("INPUT COUNT:", page.locator("input").count())

        logger.debug(f"Type query: {term_to_search}")
        page.locator("input[type='text'], input").first.fill(term_to_search)

        logger.debug("Presse Enter")
        page.keyboard.press("Enter")

        logger.debug("Wait for results (2s)")
        page.wait_for_timeout(2000)

        logger.debug("Extract HTML")
        html = page.content()

        logger.debug("Search for MeSH IDs")
        matches = re.findall(r"\bD\d+\b", html)

        logger.debug("Close browser")
        browser.close()

        logger.debug("Done")

        if not matches:
            return []

        return [[list(set(matches))[0], term_to_search, term_to_search]]