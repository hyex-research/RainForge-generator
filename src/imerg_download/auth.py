"""Earthdata (URS) authentication for GES DISC downloads.

No credentials are ever hard-coded.  Username/password are read at runtime from
``~/.netrc`` (entry ``machine urs.earthdata.nasa.gov``).  A cookie jar is
persisted to ``~/.urs_cookies`` so repeated runs reuse the URS session, exactly
like the wget/curl recipes NASA documents.

The :class:`SessionWithHeaderRedirection` pattern is the canonical Earthdata
download recipe: it follows the URS OAuth redirect chain but strips the basic
``Authorization`` header on cross-host hops that are *not* the URS auth host, so
credentials are never leaked to the data host.
"""

from __future__ import annotations

import logging
import netrc
import os
from http.cookiejar import MozillaCookieJar
from pathlib import Path

import requests

log = logging.getLogger(__name__)

URS_HOST = "urs.earthdata.nasa.gov"
DEFAULT_NETRC = Path.home() / ".netrc"
DEFAULT_COOKIES = Path.home() / ".urs_cookies"


class EarthdataAuthError(RuntimeError):
    """Raised when credentials are missing/invalid or URS rejects the login."""


class SessionWithHeaderRedirection(requests.Session):
    """requests.Session that keeps URS auth across redirects but not cross-host."""

    def __init__(self, username: str, password: str):
        super().__init__()
        self.auth = (username, password)

    def rebuild_auth(self, prepared_request, response):  # noqa: D401
        headers = prepared_request.headers
        redirect_url = prepared_request.url
        if "Authorization" in headers:
            orig = requests.utils.urlparse(response.request.url)
            redir = requests.utils.urlparse(redirect_url)
            if (
                orig.hostname != redir.hostname
                and redir.hostname != URS_HOST
                and orig.hostname != URS_HOST
            ):
                del headers["Authorization"]


def _read_netrc(netrc_path: Path) -> tuple[str, str]:
    if not netrc_path.exists():
        raise EarthdataAuthError(
            f"No .netrc found at {netrc_path}.\n"
            "Create it with your Earthdata Login credentials:\n\n"
            "  machine urs.earthdata.nasa.gov\n"
            "      login YOUR_USERNAME\n"
            "      password YOUR_PASSWORD\n\n"
            "Then: chmod 600 ~/.netrc\n"
            "Register at https://urs.earthdata.nasa.gov and authorize the "
            "'NASA GESDISC DATA ARCHIVE' application under your profile."
        )
    try:
        auth = netrc.netrc(str(netrc_path)).authenticators(URS_HOST)
    except (netrc.NetrcParseError, OSError) as exc:
        raise EarthdataAuthError(f"Could not parse {netrc_path}: {exc}") from exc
    if not auth:
        raise EarthdataAuthError(
            f"{netrc_path} has no entry for '{URS_HOST}'. Add:\n\n"
            "  machine urs.earthdata.nasa.gov\n"
            "      login YOUR_USERNAME\n"
            "      password YOUR_PASSWORD\n"
        )
    login, _, password = auth
    if not login or not password:
        raise EarthdataAuthError(f"Empty login/password for '{URS_HOST}' in {netrc_path}.")
    return login, password


def make_session(
    netrc_path: os.PathLike | str | None = None,
    cookies_path: os.PathLike | str | None = None,
) -> requests.Session:
    """Build an authenticated session ready to download GES DISC subsets.

    Credentials come from ``netrc_path`` (default ``~/.netrc``); the cookie jar
    is loaded from / saved to ``cookies_path`` (default ``~/.urs_cookies``).
    """

    netrc_path = Path(netrc_path) if netrc_path else DEFAULT_NETRC
    cookies_path = Path(cookies_path) if cookies_path else DEFAULT_COOKIES

    login, password = _read_netrc(netrc_path)
    session = SessionWithHeaderRedirection(login, password)

    jar = MozillaCookieJar(str(cookies_path))
    if cookies_path.exists():
        try:
            jar.load(ignore_discard=True, ignore_expires=True)
        except Exception as exc:  # corrupt jar -> start fresh, don't crash
            log.warning("Could not load cookie jar %s (%s); starting fresh.",
                        cookies_path, exc)
    session.cookies = jar
    # Stash the path so callers can persist after a run.
    session._urs_cookies_path = cookies_path  # type: ignore[attr-defined]
    log.info("Earthdata session ready for user '%s' (cookies: %s).", login, cookies_path)
    return session


def save_cookies(session: requests.Session) -> None:
    """Persist the session cookie jar back to ~/.urs_cookies (best effort)."""

    jar = session.cookies
    path = getattr(session, "_urs_cookies_path", None)
    if isinstance(jar, MozillaCookieJar) and path is not None:
        try:
            jar.save(ignore_discard=True, ignore_expires=True)
        except Exception as exc:
            log.warning("Could not save cookie jar %s (%s).", path, exc)
