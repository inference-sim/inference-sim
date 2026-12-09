# Generated from blis-substrate contracts/harness/oracle/hf_fetch.py by `go run github.com/inference-sim/inference-sim/substrate/contracts/harness/cmd/harnessfiles`; do not edit.
"""The Hugging Face fetch policy every engine repository's oracle uses, in one place, so a security
or retry fix reaches every fetcher at once.

Only https on huggingface.co or its CDN is fetched, and a redirect is followed only there. HF_TOKEN,
if set, is sent as "Authorization: Bearer $HF_TOKEN" as an unredirected header, so urllib never
copies it onto a redirect; HubRedirect puts it back on a redirect to huggingface.co itself (the
Hub's /resolve/ answers with a 307 to /api/resolve-cache/, which checks gated access) and strips
any Authorization header off every other host. A 429, a 5xx or a transport failure is retried with
exponential backoff (1s, capped at 10s, 4 attempts), honouring Retry-After (seconds or an HTTP-date,
capped at 60s so a job does not stall).

Standard library only. A script under oracle/<dir>/ imports it after adding oracle/ to sys.path
(-I leaves the script directory off sys.path).
"""
import datetime
import email.utils
import http.client
import os
import time
import urllib.error
import urllib.parse
import urllib.request

HOSTS_OK = ("huggingface.co", ".huggingface.co", ".hf.co")
TIMEOUT_S = 60
MAX_ATTEMPTS = 4
BACKOFF_S = 1.0
BACKOFF_CAP_S = 10.0
RETRY_AFTER_CAP_S = 60.0

# What a urllib fetch raises when it fails; is_retryable decides which of these to retry.
FETCH_ERRORS = (OSError, urllib.error.URLError, http.client.HTTPException)


class Refused(Exception):
    """A URL or redirect target that is not https on huggingface.co or its CDN."""


def host_allowed(host):
    host = (host or "").lower()
    return any(host == h or (h.startswith(".") and host.endswith(h)) for h in HOSTS_OK)


def check_url(url):
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or not host_allowed(u.hostname):
        raise Refused(f"refusing to fetch {url!r}: only https on huggingface.co is allowed")


class HubRedirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to https on huggingface.co or its CDN; the token goes to
    huggingface.co itself and nowhere else."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urllib.parse.urlsplit(urllib.parse.urljoin(req.full_url, newurl))
        if u.scheme != "https" or not host_allowed(u.hostname):
            raise Refused(f"redirect to {newurl!r} refused: only https on huggingface.co or its CDN is allowed")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is None:
            return new
        if u.hostname.lower() == "huggingface.co":
            # The Hub answers /resolve/ with a 307 to /api/resolve-cache/ on huggingface.co, which
            # checks gated access too, so the unredirected token goes on that hop and no other.
            token = req.get_header("Authorization")
            if token:
                new.add_unredirected_header("Authorization", token)
        else:
            new.remove_header("Authorization")
        return new


def request(url, headers=None):
    """A Request for url; HF_TOKEN, if set, is an unredirected bearer token."""
    req = urllib.request.Request(url, headers=headers or {})
    if os.environ.get("HF_TOKEN"):
        req.add_unredirected_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    return req


def is_retryable(err):
    if isinstance(err, urllib.error.HTTPError):
        return err.code == 429 or 500 <= err.code <= 599
    # Any transport-level failure is retryable (dropped connection, timeout, etc.).
    return isinstance(err, FETCH_ERRORS)


def retry_after(err):
    """Seconds from the error's Retry-After header, if present and parseable, else None."""
    headers = None
    if isinstance(err, urllib.error.HTTPError):
        headers = err.headers
    else:
        resp = getattr(err, "response", None)
        if resp is not None:
            headers = getattr(resp, "headers", None)
    if headers is None:
        return None
    try:
        val = headers.get("Retry-After")
    except Exception:
        return None
    if not val:
        return None
    val = str(val).strip()
    try:
        secs = float(val)
    except ValueError:
        pass
    else:
        # A negative or nan value would make time.sleep raise; inf is capped by the caller.
        return secs if secs >= 0 else None
    try:
        dt = email.utils.parsedate_to_datetime(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return max(0.0, (dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds())


def backoff(err, delay, sleep=time.sleep):
    """Sleeps before the next attempt: the server's Retry-After, capped at RETRY_AFTER_CAP_S, if it
    sent one, else delay, capped at BACKOFF_CAP_S. Returns the delay for the attempt after."""
    wait = retry_after(err)
    if wait is not None:
        sleep(min(wait, RETRY_AFTER_CAP_S))
        return delay
    sleep(min(delay, BACKOFF_CAP_S))
    return delay * 2


def get(url, headers=None, opener=None, sleep=time.sleep, limit=None):
    """The bytes at url (https on huggingface.co only), at most limit of them if limit is set,
    retried as the module docstring says. `opener` (called as opener(req, timeout=...)) and `sleep`
    are injected for tests; callers in production leave them unset."""
    check_url(url)
    op = opener if opener is not None else urllib.request.build_opener(HubRedirect).open
    delay = BACKOFF_S
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with op(request(url, headers), timeout=TIMEOUT_S) as r:
                return r.read() if limit is None else r.read(limit)
        except FETCH_ERRORS as e:
            if not is_retryable(e) or attempt == MAX_ATTEMPTS:
                raise
            delay = backoff(e, delay, sleep)
    raise AssertionError("unreachable")
