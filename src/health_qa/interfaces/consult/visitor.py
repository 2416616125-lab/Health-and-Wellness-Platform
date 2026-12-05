import re
from hashlib import sha256
from secrets import token_urlsafe
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response


VISITOR_COOKIE = "health_qa_visitor"
VISITOR_PREFIX = "visitor:"
VISITOR_COOKIE_SECONDS = 365 * 24 * 60 * 60
VISITOR_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


def _visitor_token(request: Request) -> str | None:
    token = request.cookies.get(VISITOR_COOKIE, "")
    return token if VISITOR_TOKEN.fullmatch(token) else None


def visitor_owner(token: str) -> str:
    return VISITOR_PREFIX + sha256(token.encode("ascii")).hexdigest()


def start_visitor(request: Request, response: Response) -> str:
    token = _visitor_token(request)
    if token is None:
        token = token_urlsafe(32)
        response.set_cookie(VISITOR_COOKIE, token, max_age=VISITOR_COOKIE_SECONDS,
                            httponly=True, samesite="lax", secure=request.url.scheme == "https")
    return visitor_owner(token)


def require_visitor(request: Request) -> str:
    token = _visitor_token(request)
    if token is None:
        raise HTTPException(404, "找不到此咨询会话。", headers={"Cache-Control": "no-store"})
    return visitor_owner(token)


VisitorOwner = Annotated[str, Depends(require_visitor)]
