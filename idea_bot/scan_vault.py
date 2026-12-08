import argparse
import os
from pathlib import Path

from idea_bot.repositories.obsidian import ObsidianRepository, VaultReadIssue
from idea_bot.services.obsidian_scan import scan_vault


def main() -> int:
    """Запускает локальное сканирование и выводит сводку без содержимого заметок."""
    parser = argparse.ArgumentParser(description="Сканирует Markdown в хранилище Obsidian.")
    parser.add_argument(
        "vault",
        nargs="?",
        type=Path,
        default=os.environ.get("OBSIDIAN_VAULT_PATH", "").strip() or None,
        help="путь к хранилищу, по умолчанию из OBSIDIAN_VAULT_PATH",
    )
    args = parser.parse_args()
    if args.vault is None:
        parser.error("Укажите путь к хранилищу или задайте OBSIDIAN_VAULT_PATH.")
    try:
        repository = ObsidianRepository(args.vault)
    except ValueError as error:
        parser.exit(2, f"{error}\n")

    notes = chunks = links = notes_with_properties = yaml_errors = skipped = 0
    for result in scan_vault(repository):
        if isinstance(result, VaultReadIssue):
            skipped += 1
            continue
        notes += 1
        chunks += len(result.chunks)
        links += len(result.links)
        notes_with_properties += bool(result.properties)
        yaml_errors += result.invalid_frontmatter

    print(
        f"Заметок — {notes}\n"
        f"Фрагментов — {chunks}\n"
        f"Исходящих ссылок — {links}\n"
        f"Заметок со свойствами YAML — {notes_with_properties}\n"
        f"Ошибок в свойствах YAML — {yaml_errors}\n"
        f"Ошибок чтения файлов и папок — {skipped}"
    )
    return 1 if skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
