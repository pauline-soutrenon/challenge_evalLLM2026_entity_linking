import time
from typing import Dict
from utils.common import setup_logger

logger = setup_logger(
    name="wikipedia",
    log_file="logs/pipeline.log"
)

# timestamp of last request
last_request_time = 0


def rate_limit(max_requests_per_minute: int = 180):
    """
    This function ensure a minimum delay between consecutive requests. It checks how much time has elapsed since the last request and if the elapsed time is shorter than `request_interval`, the execution is paused for the remaining required duration.

    Global variables:
        last_request_time (float):
            Timestamp of the last executed request.

    Constants:
        REQUEST_INTERVAL (float):
            Minimum allowed interval between two requests, in seconds.
    """
    global last_request_time

    request_interval = 60 / max_requests_per_minute

    elapsed = time.time() - last_request_time

    if elapsed < request_interval:
        time.sleep(request_interval - elapsed)

    last_request_time = time.time()


def wikipedia_exact_search(session, title: str, url: str) -> Dict:
    """
    Perform an exact title lookup on the Wikipedia API and retrieve English title.
    This function queries the Wikipedia API using the "titles" parameter to check
    whether a page with the given title exists. If the page exists, the function attempts to retrieve the corresponding English title via language links.

    Args:
        session: an HTTP session object used to perform the API request
        title (str): the exact Wikipedia page title to look up
        url (str): the Wikipedia API URL

    Returns:
        Dict: a dictionary with the following structure:
            {
                "exists": bool,          # whether the page exists
                "matched_title": str | None,  # page title
                "english_title": str | None   # English title if available
            }
    """
    rate_limit()

    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "redirects": 1,
        "prop": "langlinks",
        "lllang": "en",
        "lllimit": 500
    }

    try:
        data = session.get(url, params=params, timeout=5).json()
    except Exception as e:
        logger.error(f"Wikipedia exact lookup failed: {e}")
        return {
            "exists": False,
            "matched_title": None,
            "english_title": None
        }

    pages = data.get("query", {}).get("pages", {})
    page = next(iter(pages.values()), None)

    if not page or page.get("pageid", -1) == -1:
        return {
            "exists": False,
            "matched_title": None,
            "english_title": None
        }

    english_title = next(
        (x["*"] for x in page.get("langlinks", []) if x["lang"] == "en"),
        None
    )

    return {
        "exists": True,
        "matched_title": page["title"],
        "english_title": english_title
    }


def wikipedia_search(session, term_to_search: str, url: str) -> str | None:
    """
    Search Wikipedia for a given query string and return the best matching title.
    This function uses the Wikipedia API search endpoint to retrieve the most
    relevant page title for the provided query. Only the top result is returned.

    Args:
        session: an HTTP session object used to perform the API request
        term_to_search (str): term to search
        url (str): Wikipedia API URL

    Returns:
        str | None: title of the best matching Wikipedia page if found, otherwise None.
    """
    rate_limit()

    params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": term_to_search,
        "srlimit": 1
    }

    try:
        data = session.get(url, params=params, timeout=5).json()
    except Exception as e:
        logger.error(f"Wikipedia search failed: {e}")
        return None

    results = data.get("query", {}).get("search", [])

    if not results:
        return None

    return results[0]["title"]


def get_wikipedia_info(session, term_to_search: str, lang: str = "fr") -> Dict:
    """
    Retrieve Wikipedia page information using a multi-step lookup strategy.
    This function attempts to determine whether a Wikipedia page exists for the
    given term and retrieve its English title. The lookup process follows three steps:
    1. Attempt an exact title match
    2. If not found, perform a search query to obtain the best matching title
    3. Retry an exact lookup using the best-matching title

    Args:
        session: HTTP session object used to perform the API requests
        term_to_search (str): term to search
        lang (str, optional): Wikipedia language edition to query (default is "fr")

    Returns:
        Dict:
            A dictionary with the following structure:
            {
                "exists": bool,               # whether a page exists
                "matched_title": str | None,  # best-matching title
                "english_title": str | None   # English title if available
            }
    """
    url = f"https://{lang}.wikipedia.org/w/api.php"

    # 1. Try exact
    result = wikipedia_exact_search(session, term_to_search, url)
    if result.get("exists"):
        return result

    # 2. Search fallback
    best_title = wikipedia_search(session, term_to_search, url)
    if not best_title:
        return {
            "exists": False,
            "matched_title": None,
            "english_title": None
        }

    # 3. Retry exact with normalized title
    result = wikipedia_exact_search(session, best_title, url)

    if result.get("exists"):
        return result

    return {
        "exists": False,
        "matched_title": best_title,
        "english_title": None
    }
