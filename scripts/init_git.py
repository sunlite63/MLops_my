"""Для ZIP: создаёт Git-историю, необходимую DVC Experiments. Сеть не используется."""

import subprocess
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        subprocess.run(["git", "init"], cwd=root, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=root, capture_output=True, check=False
    )
    if head.returncode == 0:
        print("Git-история уже существует; файлы и коммиты сохранены")
        return
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=MLOps local setup",
            "-c",
            "user.email=mlops@localhost",
            "commit",
            "-m",
            "Initialize MLOps example",
        ],
        cwd=root,
        check=True,
    )
    print("Создан начальный локальный коммит; можно запускать DVC Experiments")


if __name__ == "__main__":
    main()
