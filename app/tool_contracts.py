"""Общие формы ошибок и входных данных инструментов чтения."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

ErrorCode = Literal[
    "invalid_arguments",
    "unknown_tool",
    "weather_timeout",
    "weather_unavailable",
    "weather_invalid_response",
    "schedule_unavailable",
    "schedule_invalid_data",
]

ERROR_MESSAGES: dict[ErrorCode, str] = {
    "invalid_arguments": "Аргументы инструмента недопустимы.",
    "unknown_tool": "Инструмент не опубликован на сервере.",
    "weather_timeout": "Сервис погоды не ответил вовремя.",
    "weather_unavailable": "Сервис погоды сейчас недоступен.",
    "weather_invalid_response": "Сервис погоды вернул некорректные данные.",
    "schedule_unavailable": "Источник расписания недоступен.",
    "schedule_invalid_data": "Данные расписания некорректны.",
}


class ToolModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ToolFailure(ToolModel):
    status: Literal["error"] = "error"
    code: ErrorCode
    message: str


class ToolDataError(Exception):
    def __init__(self, code: ErrorCode):
        self.code = code
        super().__init__(ERROR_MESSAGES[code])
