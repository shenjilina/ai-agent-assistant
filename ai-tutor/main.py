"""AI Tutor 命令行入口。"""

from config import ConfigError, load_settings
from model import EmptyContentError, TutorSession
from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError
from schemas import AnswerSummary

HELP_TEXT = """可用命令：
  /role <角色>    切换专家角色，例如 /role Python 面试官
  /role           查看当前角色
  /extract [文本] 提取结构化信息（缺省使用上一个回答）
  /clear          清空多轮对话历史
  /help           显示帮助
  /exit           退出"""


def handle_stream(session: TutorSession, question: str) -> None:
    print(f"{session.role} > ", end="", flush=True)
    try:
        for piece in session.stream_reply(question):
            print(piece, end="", flush=True)
        print()
    except AuthenticationError:
        print("\n[鉴权失败] 请检查 OPENAI_API_KEY 是否正确。")
    except RateLimitError:
        print("\n[限流] 额度不足或请求过快，请稍后重试。")
    except APIConnectionError:
        print("\n[网络异常] 无法连接模型服务，请检查 OPENAI_BASE_URL 与网络。")
    except APIStatusError as exc:
        print(f"\n[服务异常] HTTP {exc.status_code}: {exc.message}")
    except KeyboardInterrupt:
        print("\n[已中断本次回答]")
    except Exception as exc:  # noqa: BLE001
        print(f"\n[未知错误] {type(exc).__name__}: {exc}")


def handle_extract(session: TutorSession, text: str) -> None:
    try:
        summary = session.extract(AnswerSummary, text or None)
    except EmptyContentError as exc:
        print(f"[提示] {exc}")
        return
    except AuthenticationError:
        print("[鉴权失败] 请检查 OPENAI_API_KEY。")
        return
    except APIConnectionError:
        print("[网络异常] 无法连接模型服务。")
        return
    except APIStatusError as exc:
        print(f"[服务异常] HTTP {exc.status_code}: {exc.message}")
        return
    except Exception as exc:  # noqa: BLE001
        print(f"[提取失败] {type(exc).__name__}: {exc}")
        return

    print(summary.model_dump_json(indent=2))


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"[配置错误] {exc}")
        return 1

    session = TutorSession(settings)
    print(f"AI Tutor 已就绪，当前角色：{session.role}")
    print("输入 /help 查看命令，/exit 退出\n")

    while True:
        try:
            raw = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0

        if not raw:
            continue

        if raw.startswith("/"):
            command, _, argument = raw.partition(" ")
            argument = argument.strip()
            command = command.lower()

            if command in ("/exit", "/quit"):
                print("再见。")
                return 0
            if command == "/help":
                print(HELP_TEXT)
            elif command == "/role":
                if argument:
                    previous = session.role
                    session.switch_role(argument)
                    print(f"角色已切换：{previous} -> {argument}")
                else:
                    print(f"当前角色：{session.role}")
            elif command == "/clear":
                session.clear()
                print("对话历史已清空。")
            elif command == "/extract":
                handle_extract(session, argument)
            else:
                print("未知命令，输入 /help 查看帮助。")
            continue

        handle_stream(session, raw)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
