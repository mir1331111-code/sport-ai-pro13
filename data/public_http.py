"""Public fixture and result routing. Private API clients keep their own connection policy."""
import os
from urllib.parse import urlsplit

import requests


# App.py clears proxy variables for other clients. Resolve only these public hosts
# before that happens, respecting NO_PROXY and without loading .netrc credentials.
_ROUTES = {
    host: requests.utils.get_environ_proxies(f"https://{host}/")
    for host in ("site.api.espn.com", "www.thesportsdb.com", "www.football-data.co.uk", "api.openligadb.de")
}


def public_proxies(url):
    parsed = urlsplit(url)
    return dict(_ROUTES.get(parsed.hostname, {})) if parsed.scheme == "https" else {}


def public_ca_bundle():
    """Honor an installed CA bundle without enabling implicit account credentials."""
    return os.getenv("REQUESTS_CA_BUNDLE") or os.getenv("CURL_CA_BUNDLE") or True
