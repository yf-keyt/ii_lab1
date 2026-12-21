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
    "invalid_timezone",
    "timezone_required",
    "timezone_mismatch",
    "timezone_changed",
    "clarification_expired",
    "time_missing",
    "subject_missing",
    "time_unclear",
    "ambiguous_local_time",
    "nonexistent_local_time",
    "reminder_past",
    "confirmation_denied",
    "confirmation_expired",
    "reminder_unavailable",
    "mcp_unavailable",
    "mcp_invalid_result",
    "access_denied",
    "materials_unavailable",
    "materials_invalid_data",
]

ERROR_MESSAGES: dict[ErrorCode, str] = {
    "invalid_arguments": "Аргументы инструмента недопустимы.",
    "unknown_tool": "Инструмент не опубликован на сервере.",
    "weather_timeout": "Сервис погоды не ответил вовремя.",
    "weather_unavailable": "Сервис погоды сейчас недоступен.",
    "weather_invalid_response": "Сервис погоды вернул некорректные данные.",
    "schedule_unavailable": "Источник расписания недоступен.",
    "schedule_invalid_data": "Данные расписания некорректны.",
    "invalid_timezone": "Укажите зону IANA, например /timezone Europe/Moscow.",
    "timezone_required": "Сначала укажите часовой пояс командой /timezone.",
    "timezone_mismatch": "Смещение или часовой пояс не удалось подтвердить по настройке /timezone. "
    "Укажите дату и время в сохранённой зоне или измените её и повторите запрос.",
    "timezone_changed": "Часовой пояс изменился. Повторите запрос с датой и временем.",
    "clarification_expired": "Уточнение больше не действует. Повторите запрос целиком.",
    "subject_missing": "О чём напомнить?",
    "time_missing": "Во сколько напомнить?",
    "time_unclear": "Уточните дату и время напоминания, например 2030-10-12 19:00.",
    "ambiguous_local_time": "При переводе часов это время наступает дважды. "
    "Укажите время с явным смещением от UTC.",
    "nonexistent_local_time": "Из-за перевода часов такого местного времени нет. "
    "Выберите другое время.",
    "reminder_past": "Время напоминания должно быть в будущем.",
    "confirmation_denied": "Это действие недоступно для подтверждения.",
    "confirmation_expired": "Срок подтверждения истёк. Подготовьте напоминание заново.",
    "reminder_unavailable": "Статус записи пока не подтверждён. Повторите подтверждение.",
    "mcp_unavailable": "Инструменты сейчас недоступны. Попробуйте позже.",
    "mcp_invalid_result": "Инструмент вернул некорректные данные. Попробуйте позже.",
    "access_denied": "Эта операция недоступна в выбранном режиме.",
    "materials_unavailable": "Поиск по учебным материалам сейчас недоступен.",
    "materials_invalid_data": "Данные учебных материалов не прошли проверку.",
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
