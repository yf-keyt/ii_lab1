"""Проверка уже работающего приложения: python -m app.healthcheck."""

import argparse
import json
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener

from app.config import ConfigError, Settings


def diagnostics(body):
    fields = (
        "status",
        "database",
        "polling",
        "workers",
        "notifications",
        "pending_replies",
        "retryable_replies",
        "llm",
        "mcp",
        "delivery",
        "answer",
        "last_answer_seconds_ago",
        "last_llm_seconds_ago",
        "last_mcp_seconds_ago",
        "last_delivery_seconds_ago",
    )
    print("Диагностика", {k: body[k] for k in fields if k in body})


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверить приложение и подключение БД")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--ready", action="store_true")
    args = parser.parse_args()
    try:
        settings = Settings.load(args.env_file)
        # Системный HTTP_PROXY не должен перехватывать локальную проверку.
        with build_opener(ProxyHandler({})).open(
            f"http://127.0.0.1:{settings.health_port}/" + ("ready" if args.ready else "health"),
            timeout=5,
        ) as response:
            body = json.load(response)
        if not isinstance(body, dict) or body.get("status") != "ok":
            raise ValueError
    except ConfigError as exc:
        print(str(exc))
        return 1
    except HTTPError as exc:
        try:
            body = json.load(exc)
            if not isinstance(body, dict):
                raise ValueError
            diagnostics(body)
        except (ValueError, AttributeError, OSError):
            print("Нет данных о готовности.")
        return 1
    except (URLError, OSError, ValueError):
        print("Приложение не готово: проверьте запуск бота, подключение БД и логи.")
        return 1
    diagnostics(body)
    print("Telegram polling и схема PostgreSQL доступны.")
    if not args.ready:
        print("Недавняя генерация и доставка подтверждены.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
