from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from health_qa.interfaces.consult.visitor import start_visitor


CONSULT_DIR = Path(__file__).parent
router = APIRouter()


# 首页与既有咨询入口共享页面及浏览器访客标识。
@router.get("/", include_in_schema=False)
@router.get("/consult", include_in_schema=False)
def consult_page(request: Request) -> FileResponse:
    response = FileResponse(CONSULT_DIR / "index.html", media_type="text/html", headers={"Cache-Control": "no-store"})
    start_visitor(request, response)
    return response
