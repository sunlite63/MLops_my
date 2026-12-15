"""Создаёт локальные ключи Airflow. Повторный запуск сохраняет существующий файл."""

import base64
import secrets
from pathlib import Path


def main() -> None:
    path = Path(".env.airflow")
    if path.exists():
        print(".env.airflow уже существует; настройки сохранены")
        return
    values = {
        "AIRFLOW_DB_PASSWORD": secrets.token_hex(24),
        "AIRFLOW_FERNET_KEY": base64.urlsafe_b64encode(secrets.token_bytes(32)).decode(),
        "AIRFLOW_SECRET_KEY": secrets.token_hex(32),
        "AIRFLOW_ADMIN_PASSWORD": secrets.token_urlsafe(18),
    }
    path.write_text("".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    print("Создан .env.airflow. Логин: admin; пароль находится в AIRFLOW_ADMIN_PASSWORD.")


if __name__ == "__main__":
    main()
