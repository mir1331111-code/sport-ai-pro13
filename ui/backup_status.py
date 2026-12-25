"""Short, non-sensitive backup diagnostics shared by the sidebar and settings."""


def backup_label(status):
    if not status:
        return "Резервная копия · проверка ещё не выполнена"
    if status.get("ok"):
        return "Резервная копия · проверена"
    reason = {
        "running": "проверка в фоне…",
        "not_configured": "GITHUB_TOKEN не задан",
        "not_initialized": "Gist ещё не создан",
        "no_remote_backup": "Gist пока без копии",
        "local_different": "есть отличия от локальной базы",
    }.get(status.get("state"))
    if not reason:
        message = str(status.get("message") or "").casefold()
        reasons = (
            (("incomplete", "missing from gist", "no text content"), "отсутствует часть архива"),
            (("checksum", "integrity_check"), "ошибка проверки данных"),
            (("http 401",), "проверьте срок действия токена"),
            (("http 403",), "GitHub отказал в доступе, проверьте права Gists и лимиты"),
            (("http 404",), "проверьте доступ к Gist и его идентификатор"),
            (("http 422",), "GitHub отклонил обновление архива (422)"),
            (("http 5",), "временная ошибка сервера GitHub"),
            (("http 429",), "исчерпан лимит GitHub"),
            (("cannot decrypt", "does not decrypt"), "нужен исходный ключ расшифровки"),
            (("non-public", "visibility"), "закрытый доступ к Gist не подтверждён"),
            (("fewer rows", "remote state was preserved", "remote data was preserved",
              "remote portfolio state was preserved"), "конфликт версий, удалённая копия сохранена"),
            (("limit", "http 413"), "превышен лимит размера"),
            (("timed out", "connectionerror", "connection refused"), "нет связи с GitHub"),
            (("durable portfolio", "durable app state"), "состояние приложения не сохранено"),
        )
        reason = next((label for tokens, label in reasons if any(t in message for t in tokens)),
                      "не удалось подтвердить целостность")
    stage = {"read": "чтение", "snapshot": "снимок", "compress": "сжатие",
             "upload": "отправка", "verify": "проверка после отправки"}.get(status.get("stage"))
    if stage:
        reason += f" ({stage})"
    return "Резервная копия · " + reason
