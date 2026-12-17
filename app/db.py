import asyncpg

from app.config import ReminderDatabase, Settings

# Запас для healthcheck и фоновых задач при занятых обработчиках.
SERVICE_CONNECTIONS = 4


async def create_pool(settings: Settings | ReminderDatabase) -> asyncpg.Pool:
    pool = await asyncpg.create_pool(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
        min_size=1,
        max_size=(
            settings.max_concurrent_updates + SERVICE_CONNECTIONS
            if isinstance(settings, Settings)
            else 5
        ),
        timeout=5,
        command_timeout=5,
    )
    try:
        await pool.fetchval("SELECT 1", timeout=3)
    except BaseException:
        await pool.close()
        raise
    return pool
