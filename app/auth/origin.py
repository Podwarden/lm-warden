from urllib.parse import urlsplit

from fastapi import HTTPException, Request, status


def _normalize(origin: str) -> str:
    return origin.rstrip("/")


def _first(value: str | None) -> str | None:
    # X-Forwarded-* may be a comma list (proxy chain); take the client-most.
    if value is None:
        return None
    return value.split(",")[0].strip()


def _derived_origin(request: Request) -> str | None:
    """The origin this request was actually addressed to, or None.

    Prefers the proxy's forwarded view, falling back to the request's own
    Host and scheme so a proxy that sets no X-Forwarded-* still works.
    """
    proto = _first(request.headers.get("x-forwarded-proto")) or request.url.scheme
    host = _first(request.headers.get("x-forwarded-host")) or request.headers.get("host")
    if not proto or not host:
        return None
    return _normalize(f"{proto}://{host}")


#: The port a scheme means when an origin names none.
_DEFAULT_PORTS = {"http": 80, "https": 443}


def _origin_parts(origin: str) -> tuple[str, str, int | None] | None:
    """``(scheme, host, port)`` of a bare ``scheme://host[:port]`` origin, or None.

    The host is lower-cased (``urlsplit`` does that) and ``port`` is None when
    the origin names none. Anything else -- ``null``, a path, a query,
    userinfo, a scheme other than http(s), a port that is not a port -- is None.
    """
    # urlsplit silently drops tab, CR and LF: refuse what it would rewrite.
    if any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in origin):
        return None
    try:
        parts = urlsplit(origin)
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    if parts.scheme not in _DEFAULT_PORTS or not host:
        return None
    if parts.path or parts.query or parts.fragment or "@" in parts.netloc:
        return None
    return parts.scheme, host, port


def _https_upgrade_of(got: str, derived: str) -> bool:
    """``got`` is ``https://H[:p]`` and ``derived`` is ``http://H[:p]``: the same
    host, and the same port by effective value.

    Ports compare by effective value: an Origin with no port means 443. On the
    derived side the port is the one the request was sent to, from Host. A
    browser on ``https://H`` sends a bare ``Host: H``, so a bare Host means 443
    too; ``Host: H:443`` is the same port; ``Host: H:8080`` is another one.
    """
    g, d = _origin_parts(got), _origin_parts(derived)
    if g is None or d is None or g[0] != "https" or d[0] != "http" or g[1] != d[1]:
        return False
    https = _DEFAULT_PORTS["https"]
    return (g[2] or https) == (d[2] or https)


def origin_allowed(
    request: Request,
    origin: str,
    allowed_origins: tuple[str, ...],
    trust_proxy_origin: bool = False,
    derive_from_request: bool = False,
) -> bool:
    """Whether ``origin`` is one this app is served on.

    The one allow-list every origin check uses: the configured origins
    (VW_FRONTEND_ORIGIN), then -- only when the operator trusts the proxy, or
    configured nothing -- the origin this request was addressed to.
    """
    got_norm = _normalize(origin)
    if any(got_norm == _normalize(a) for a in allowed_origins):
        return True

    # Derive the origin this request was addressed to and compare. Two callers
    # want this: an operator who opted into trusting the proxy, and a
    # deployment that configured no origin at all.
    #
    # It is not a hole. A browser sets both Origin and Host, and a page cannot
    # forge Host on a cross-site fetch — so comparing them still answers the
    # question CSRF protection asks ("did this come from where it was sent
    # to?"). The alternative, a hardcoded localhost, answers a question nobody
    # asked and 403s every real deployment behind a proxy.
    #
    # A TLS edge LM Warden does not trust for X-Forwarded-Proto (LM Warden OS's
    # own Caddy, a load balancer, Cloudflare) talks https to the browser and
    # plain http to us, so the derived origin is http://H while the browser
    # says https://H (#372). That is accepted when the host and the effective
    # port match (see _https_upgrade_of). It is safe for the same reason as
    # above: only a party that serves H over https can make a browser send
    # ``Origin: https://H``, and the browser sets Host, so a cross-site page
    # still cannot make the two agree. It is an upgrade only: an http Origin
    # against a derived https origin, another host or port, and ``null`` stay
    # refused.
    if trust_proxy_origin or derive_from_request:
        derived = _derived_origin(request)
        if derived is not None and (got_norm == derived or _https_upgrade_of(got_norm, derived)):
            return True
    return False


def settings_origin_allowed(request: Request, origin: str) -> bool:
    """``origin_allowed`` with the app's own settings."""
    settings = request.app.state.settings
    return origin_allowed(
        request,
        origin,
        settings.allowed_origins,
        trust_proxy_origin=settings.trust_proxy_origin,
        derive_from_request=settings.derive_origin_from_request,
    )


def browser_origin(request: Request) -> str | None:
    """The origin the browser says the request came from: ``Origin``, else the
    scheme://host of ``Referer``. None when it sent neither.

    ``Origin: null`` (a sandboxed frame, a file:// page, some redirects) is
    returned as "null": present, and never an allowed origin.
    """
    origin = request.headers.get("origin")
    if origin is not None:
        return origin.strip() or "null"
    referer = request.headers.get("referer")
    if not referer:
        return None
    parts = urlsplit(referer)
    if not parts.scheme or not parts.netloc:
        return "null"
    return f"{parts.scheme}://{parts.netloc}"


def require_matching_origin(
    request: Request,
    allowed_origins: tuple[str, ...],
    trust_proxy_origin: bool = False,
    derive_from_request: bool = False,
) -> None:
    got = request.headers.get("origin")
    if got is None:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "origin missing")
    if not origin_allowed(
        request,
        got,
        allowed_origins,
        trust_proxy_origin=trust_proxy_origin,
        derive_from_request=derive_from_request,
    ):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "origin mismatch")


def origin_check_dep(request: Request) -> None:
    settings = request.app.state.settings
    require_matching_origin(
        request,
        settings.allowed_origins,
        trust_proxy_origin=settings.trust_proxy_origin,
        derive_from_request=settings.derive_origin_from_request,
    )
