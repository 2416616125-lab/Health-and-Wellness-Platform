from ipaddress import ip_address

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, SecretStr

from health_qa.application.internal_access import LOGIN_WINDOW_SECONDS, SESSION_SECONDS, LoginRateLimited
from health_qa.domain.access import AccountsUnavailable, InternalAccount, Role
from health_qa.interfaces.consult import CONSULT_DIR


router = APIRouter()
COOKIE_NAME = "health_qa_session"
NO_STORE = {"Cache-Control": "no-store"}
DESTINATIONS = {
    Role.ADMINISTRATOR: "/admin",
    Role.MAINTAINER: "/maintenance",
}


class LoginRequest(BaseModel):
    username: str
    password: SecretStr


# 检查请求是否来自本机回环地址且符合演示限制，返回是否可使用演示账号。
def _local_demo_request(request: Request) -> bool:
    if request.client is None or request.url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        return False
    if any(header in request.headers for header in ("forwarded", "x-forwarded-for", "x-forwarded-host")):
        return False
    try:
        return ip_address(request.client.host).is_loopback
    except ValueError:
        return False


# 用会话 Cookie 查找账号。会话无效，或演示账号不满足本机访问限制时，返回 None。
def _account(request: Request) -> InternalAccount | None:
    account = request.app.state.internal_access.account_for(request.cookies.get(COOKIE_NAME, ""))
    if account is not None and account.demo and not _local_demo_request(request):
        return None
    return account


# 请求带 Origin 时核对它与应用地址。来源不一致返回 HTTP 403，通过时无返回值。
def same_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(403, "请求来源不受信任。", headers=NO_STORE)


# 根据允许的角色返回 FastAPI 授权依赖，页面和 API 可采用不同的拒绝响应。
def require_role(*roles: Role, page: bool = False):
    # 校验登录与角色，成功时把账号放进 request.state 并返回。未登录的页面跳到登录页，API 返回 401。
    def authorize(request: Request) -> InternalAccount:
        account = _account(request)
        if account is None:
            if page:
                raise HTTPException(303, headers={**NO_STORE, "Location": "/login"})
            raise HTTPException(401, "请先登录。", headers=NO_STORE)
        if account.role not in roles:
            raise HTTPException(403, "当前账号无权访问此功能。", headers=NO_STORE)
        request.state.internal_account = account
        return account

    return authorize


# 为指定目的地构造 HTTP 303 重定向，提示客户端改用 GET 打开目标。
def _redirect(location: str) -> RedirectResponse:
    return RedirectResponse(location, status_code=303, headers=NO_STORE)


# 从 JSON 请求体提取账号和密码，返回通过 Pydantic 验证的请求对象。
async def _login_request(request: Request) -> LoginRequest:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(400, "请使用内部登录表单。", headers=NO_STORE)
    try:
        return LoginRequest.model_validate(await request.json())
    except ValueError as error:
        raise HTTPException(400, "账号或密码格式有误。", headers=NO_STORE) from error


# 已登录则重定向到工作台，否则返回登录页的 HTML 文件。
@router.get("/login", include_in_schema=False)
def login_page(request: Request):
    account = _account(request)
    if account:
        return _redirect(DESTINATIONS[account.role])
    return FileResponse(CONSULT_DIR / "login.html", headers=NO_STORE)


# 对符合条件的本机演示请求返回预设账号、显示名称和密码。
@router.get("/auth/demo-accounts", dependencies=[Depends(same_origin)], include_in_schema=False)
def demo_accounts(request: Request, response: Response):
    accounts = request.app.state.internal_access.demo_accounts
    if not accounts or not _local_demo_request(request):
        raise HTTPException(404, headers=NO_STORE)
    response.headers.update({**NO_STORE, "Cross-Origin-Resource-Policy": "same-origin"})
    return [{"username": demo.account.username, "label": demo.label, "password": demo.password}
            for demo in accounts.values()]


# 验证账号密码并设置会话 Cookie，返回该角色应打开的页面路径。
@router.post("/auth/login", dependencies=[Depends(same_origin)], include_in_schema=False)
def login(request: Request, response: Response, body: LoginRequest = Depends(_login_request)):
    password = body.password.get_secret_value()
    if not 1 <= len(body.username) <= 64 or not 1 <= len(password) <= 256:
        raise HTTPException(400, "账号或密码格式有误。", headers=NO_STORE)
    try:
        session = request.app.state.internal_access.sign_in(
            body.username, password, request.client.host if request.client else "", request.cookies.get(COOKIE_NAME, ""),
            allow_demo=_local_demo_request(request),
        )
    except AccountsUnavailable as error:
        raise HTTPException(503, "内部账号服务暂不可用。请联系系统管理人员。", headers=NO_STORE) from error
    except LoginRateLimited as error:
        raise HTTPException(429, "尝试次数过多，请稍后再试。",
                            headers={**NO_STORE, "Retry-After": str(LOGIN_WINDOW_SECONDS)}) from error
    if session is None:
        raise HTTPException(401, "账号或密码错误。", headers=NO_STORE)
    account, token = session
    response.headers.update(NO_STORE)
    response.set_cookie(COOKIE_NAME, token, max_age=SESSION_SECONDS, httponly=True,
                        samesite="strict", secure=request.url.scheme == "https")
    return {"redirect": DESTINATIONS[account.role]}


# 清除后台登录令牌并返回咨询首页。
@router.post("/auth/logout", dependencies=[Depends(same_origin)], include_in_schema=False)
def logout(request: Request):
    request.app.state.internal_access.sign_out(request.cookies.get(COOKIE_NAME, ""))
    response = _redirect("/")
    response.delete_cookie(COOKIE_NAME, httponly=True, samesite="strict", secure=request.url.scheme == "https")
    return response


# 授权成功后返回系统管理工作台的入口 HTML。
@router.get("/admin", dependencies=[Depends(require_role(Role.ADMINISTRATOR, page=True))], include_in_schema=False)
def admin_page():
    return FileResponse(CONSULT_DIR / "admin.html", headers=NO_STORE)


# 授权成功后返回系统维护工作台的入口 HTML。
@router.get("/maintenance", dependencies=[Depends(require_role(Role.MAINTAINER, page=True))], include_in_schema=False)
def maintenance_page():
    return FileResponse(CONSULT_DIR / "maintenance.html", headers=NO_STORE)
