import argparse
from getpass import getpass

from health_qa.config import Settings
from health_qa.domain.access import Role
from health_qa.infrastructure.internal_accounts import InternalAccountStore


# 读取账号及角色，确认密码后创建账号并输出结果。参数或账号有误时退出。
def main() -> None:
    parser = argparse.ArgumentParser(description="创建岭康大健康循证智库内部工作台账号")
    parser.add_argument("username")
    parser.add_argument("role", type=Role, choices=list(Role))
    args = parser.parse_args()
    password = getpass("内部账号密码：")
    if password != getpass("确认密码："):
        parser.error("两次输入的密码不同。")
    try:
        InternalAccountStore(Settings().internal_accounts_path).add(args.username, password, args.role)
    except ValueError as error:
        parser.error(str(error))
    print("已创建内部账号。")


if __name__ == "__main__":
    main()
