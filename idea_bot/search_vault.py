import argparse
import os
import sys
from pathlib import Path
from textwrap import shorten
from urllib.parse import quote, urlencode

from idea_bot.config import load_database_url, load_embedding_settings, load_host_vault_path, load_ollama_base_url
from idea_bot.embedding_runtime import open_embedding_model
from idea_bot.repositories.obsidian import ObsidianRepository
from idea_bot.repositories.postgres import PostgresDatabase
from idea_bot.repositories.vector_index import PostgresVectorIndex
from idea_bot.services.index_refresh import describe_refresh
from idea_bot.services.semantic_search import IndexingError, SemanticSearch


def obsidian_uri(vault: Path, relative_path: str) -> str:
    """Формирует ссылку Obsidian на файл относительно корня хранилища."""
    if vault.is_absolute():
        target = {"path": (vault / relative_path).as_posix()}
    else:
        target = {"vault": vault.name, "file": relative_path}
    return "obsidian://open?" + urlencode(target, quote_via=quote)


def main() -> int:
    """Строит индекс или выводит результаты локального поиска."""
    parser = argparse.ArgumentParser(description="Семантический поиск по хранилищу Obsidian.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="полностью построить индекс")
    commands.add_parser("refresh", help="сверить заметки с индексом и применить изменения")
    search = commands.add_parser("search", help="найти похожие фрагменты")
    search.add_argument("query", help="поисковый запрос")
    search.add_argument("--limit", type=int, default=5, help="число результатов")
    args = parser.parse_args()
    try:
        vault_setting = os.environ.get("OBSIDIAN_VAULT_PATH", "").strip()
        if not vault_setting:
            raise ValueError("Задайте OBSIDIAN_VAULT_PATH.")
        vault = Path(vault_setting).expanduser().resolve()
        database = PostgresDatabase(load_database_url())
        host_path = load_host_vault_path()
        sources = ObsidianRepository(vault, host_path=host_path)
        with open_embedding_model(load_embedding_settings(), load_ollama_base_url()) as model:
            service = SemanticSearch(PostgresVectorIndex(database), model)
            if args.command == "build":
                stats = service.build(sources)
                print(f"Заметок в индексе — {stats.notes}\nФрагментов в индексе — {stats.chunks}")
            elif args.command == "refresh":
                stats = service.refresh(sources)
                assert stats is not None
                print(describe_refresh(stats))
                for issue in stats.issues:
                    print(issue, file=sys.stderr)
                return 1 if stats.issues else 0
            else:
                link_root = host_path or vault
                hits = service.search(args.query, limit=args.limit, vault=sources.vault_identity)
                if not hits:
                    print("В индексе нет фрагментов.")
                for hit in hits:
                    chunk = hit.chunk
                    heading = " › ".join(chunk.headings)
                    location = f"{chunk.path}, строки {chunk.start_line}–{chunk.end_line}"
                    print(f"{hit.title} · {location}")
                    if heading:
                        print(heading)
                    print(obsidian_uri(link_root, chunk.path))
                    print(shorten(chunk.text, width=240, placeholder="…"), end="\n\n")
    except (IndexingError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
