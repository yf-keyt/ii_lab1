import asyncio
import getpass
import hashlib
import os
import re
import secrets
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path

from dotenv import dotenv_values, set_key

from app.config import DEFAULT_LLM_MODEL, ConfigError, Settings
from app.db import create_pool
from scripts.common import CommandError, private_write, run_command


def prepare_env(
    root: Path,
    *,
    cloud: bool,
    ask: Callable[[str], str] = getpass.getpass,
    environ: Mapping[str, str] | None = None,
) -> Path:
    path = root / (".env.cloud" if cloud else ".env")
    existing = dotenv_values(path, interpolate=False)
    process = dict(os.environ if environ is None else environ)
    values = {**existing, **process}
    updates = {}
    if not cloud and not existing.get("LAB1_PROJECT"):
        # Pin the original path-derived project on upgrade, including its existing named volume.
        updates["LAB1_PROJECT"] = legacy_project(root)
    defaults = {
        "POSTGRES_HOST": "db" if cloud else "127.0.0.1",
        "POSTGRES_PORT": "5432",
        "POSTGRES_DB": "bot",
        "POSTGRES_USER": "bot",
        "LOG_LEVEL": "INFO",
        "HEALTH_PORT": "8080",
        "LLM_BASE_URL": "https://openrouter.ai/api/v1",
        "LLM_MODEL": DEFAULT_LLM_MODEL,
    }
    for key, default in defaults.items():
        if not values.get(key):
            updates[key] = default
    if not values.get("BOT_TOKEN"):
        updates["BOT_TOKEN"] = ask("Токен бота из BotFather (ввод скрыт): ").strip()
    if not values.get("POSTGRES_PASSWORD"):
        updates["POSTGRES_PASSWORD"] = secrets.token_urlsafe(24)
    if "TELEGRAM_PROXY_URL" not in values or (cloud and not values.get("TELEGRAM_PROXY_URL")):
        updates["TELEGRAM_PROXY_URL"] = ask(
            "URL HTTP/SOCKS5 прокси (ввод скрыт; локально Enter — без прокси): "
        ).strip()
    merged = {**values, **updates}
    if cloud and not merged.get("TELEGRAM_PROXY_URL"):
        raise ConfigError("Для облака необходимо указать внешний прокси Telegram.")
    if not merged.get("LLM_API_KEY"):
        updates["LLM_API_KEY"] = ask("API-ключ LLM-провайдера (ввод скрыт): ").strip()
        merged.update(updates)
    Settings.load(path, environ=merged)
    if not path.exists():
        private_write(path, "# Секретные настройки. Не добавляйте этот файл в Git.\n")
    for key, value in updates.items():
        set_key(path, key, value, quote_mode="always", encoding="utf-8")
    path.chmod(0o600)
    return path


def legacy_project(root: Path) -> str:
    return "itmo-local-" + hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()[:10]


def compose_command(root: Path) -> list[str]:
    project = dotenv_values(root / ".env", interpolate=False).get("LAB1_PROJECT") or legacy_project(
        root
    )
    if not re.fullmatch("itmo-local-[0-9a-f]{10}", project):
        raise ConfigError("Некорректное имя проекта LAB1_PROJECT.")
    return [
        "docker",
        "compose",
        "--project-name",
        project,
        "--project-directory",
        str(root),
        "--env-file",
        str(root / ".env"),
        "-f",
        str(root / "compose.yaml"),
        "-f",
        str(root / "compose.local.yaml"),
        "--profile",
        "cloud",
    ]


async def check_database(settings: Settings) -> None:
    pool = await create_pool(settings)
    await pool.close()


def local_main(root: Path, action: str, setup_only: bool) -> int:
    if action in {"health", "ready"}:
        args = ["--ready"] if action == "ready" else []
        return subprocess.call([sys.executable, "-m", "app.healthcheck", *args], cwd=root)
    run_command(["docker", "info"], label="Docker недоступен: запустите Docker Desktop/Engine")
    run_command(["docker", "compose", "version"], label="Проверка Docker Compose")
    if action == "up":
        path = prepare_env(root, cloud=False)
        settings = Settings.load(path)
        if settings.postgres_host not in {"127.0.0.1", "localhost"}:
            raise ConfigError("Для локального запуска POSTGRES_HOST должен быть 127.0.0.1.")
        print("Запускаем PostgreSQL и ждём готовности…", flush=True)
        run_command(
            [*compose_command(root), "up", "-d", "--wait", "--wait-timeout", "90", "db"],
            label="Запуск PostgreSQL; проверьте свободный порт и доступ к Docker Hub",
            timeout=600,
            cwd=root,
            # Один раз разбираем настройки Python-парсером; Compose получает те же значения.
            env={
                **os.environ,
                **{key.upper(): str(value) for key, value in asdict(settings).items()},
            },
        )
        try:
            asyncio.run(check_database(settings))
        except Exception:
            raise CommandError(
                "БД не прошла SELECT 1. Проверьте адрес и пароль; изменение env-файла "
                "не меняет пароль уже созданной роли PostgreSQL."
            ) from None
        print("Окружение готово, PostgreSQL отвечает на SELECT 1.", flush=True)
        if setup_only:
            print("Выберите Python из .venv в IDE и запустите модуль app из корня проекта.")
            return 0
        run_command(
            [
                *compose_command(root),
                "up",
                "-d",
                "--build",
                "--wait",
                "--wait-timeout",
                "150",
                "bot",
            ],
            label="Запуск бота в Docker. Для диагностики выполните start.sh logs",
            timeout=900,
            cwd=root,
            env={**os.environ, **{k.upper(): str(v) for k, v in asdict(settings).items()}},
        )
        print("Бот запущен в Docker. Терминал можно закрыть.")
        return 0
    if not (root / ".env").exists():
        raise CommandError("Сначала выполните первоначальную настройку: start-скрипт --setup-only.")
    command = {
        "status": ["ps"],
        "logs": ["logs", "--tail", "100", "bot"],
        "stop": ["stop", "bot", "db"],
    }[action]
    print(run_command([*compose_command(root), *command], label="Управление локальной БД"))
    return 0
