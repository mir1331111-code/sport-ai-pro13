"""Public schedule routing. Private API clients keep their own connection policy."""
from urllib.parse import urlsplit

import requests


# App.py clears proxy variables for other clients. Resolve only these public hosts
# before that happens, respecting NO_PROXY and without loading .netrc credentials.
_ROUTES = {
    host: requests.utils.get_environ_proxies(f"https://{host}/")
    for host in ("site.api.espn.com", "www.thesportsdb.com", "www.football-data.co.uk")
}


def public_proxies(url):
    parsed = urlsplit(url)
    return dict(_ROUTES.get(parsed.hostname, {})) if parsed.scheme == "https" else {}
