"""GET /api/compliance/public: the public, read-only compliance statement (issue #376).

The LM Warden OS console shows a QR code for ``<web base>/compliance`` (the UI page
/ui/compliance/, app/webui/redirects.py and lmw/src/redirects.rs) and shows it only once
this route answers 200. So it answers 200 only when there is something to show:

* the OS summary (``Settings.compliance_summary_path``, ``LM_COMPLIANCE_SUMMARY_PATH``),
  then, on a paid build only, LM Warden's own public statements
  (``Settings.compliance_lmw_summary_path``, shipped by the Enterprise image). A community
  build never shows the second file, whatever is on disk.
* 404 ``no_statement`` when neither file is there; 503 ``statement_unavailable`` when a file
  is there but none can be read. Never a 500.

The body holds the files' statements and nothing about the install: no host, address,
path, version, key or model. The route is public (app/auth/public_routes.py) and mints no
CSRF cookie.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from app.compliance.public import MISSING, Missing, Summary, Unavailable, read_summary

router = APIRouter()

PATH = "/api/compliance/public"
_HEADERS = {"Cache-Control": "no-cache"}


class PublicStatement(BaseModel):
    id: str
    title: str
    text: str


class PublicSection(BaseModel):
    #: ``os``: the LM Warden OS summary. ``lmw``: LM Warden's own (paid builds).
    source: Literal["os", "lmw"]
    #: False when the file is there but cannot be read: show "unavailable".
    available: bool
    notice: str | None
    statements: list[PublicStatement]


class PublicCompliance(BaseModel):
    sections: list[PublicSection]


def _paid(request: Request) -> bool:
    """A paid build: an edition extension set the registry's edition (app/ext). The
    registry, not an environment variable, so nothing an operator sets can turn it on."""
    reg = getattr(request.app.state, "ext", None)
    return getattr(reg, "edition", "community") != "community"


def _error(status: int, code: str) -> JSONResponse:
    return JSONResponse({"detail": {"error_code": code}}, status_code=status, headers=_HEADERS)


# HEAD answers as GET does (Starlette drops the body), for a probe that asks for no body;
# it is left out of the schema so the two do not share one operation id.
@router.head(PATH, include_in_schema=False)
@router.get(
    PATH,
    response_model=PublicCompliance,
    responses={
        404: {"description": "No statement is published"},
        503: {"description": "Unreadable"},
    },
)
def get_public_compliance(request: Request) -> Response:
    settings = request.app.state.settings
    sources: list[tuple[Literal["os", "lmw"], Summary | Missing | Unavailable]] = [
        ("os", read_summary(settings.compliance_summary_path))
    ]
    if _paid(request):
        sources.append(("lmw", read_summary(settings.compliance_lmw_summary_path)))

    sections: list[PublicSection] = []
    for source, got in sources:
        if got == MISSING:
            continue
        if isinstance(got, Summary):
            statements = [
                PublicStatement(id=s.id, title=s.title, text=s.text) for s in got.statements
            ]
            sections.append(
                PublicSection(
                    source=source, available=True, notice=got.notice, statements=statements
                )
            )
        else:
            sections.append(
                PublicSection(source=source, available=False, notice=None, statements=[])
            )

    if not sections:
        return _error(404, "no_statement")
    if not any(s.available for s in sections):
        return _error(503, "statement_unavailable")
    body = PublicCompliance(sections=sections).model_dump(mode="json")
    return JSONResponse(body, headers=_HEADERS)
