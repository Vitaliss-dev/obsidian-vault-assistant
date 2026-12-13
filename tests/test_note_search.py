from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from httpx import ReadTimeout

from idea_bot.services.note_search import (
    EvidenceAnswer,
    EvidenceModelError,
    EvidenceQuote,
    EvidenceRequest,
    EvidenceReview,
    NoteSearch,
    SearchRequest,
)
from idea_bot.services.obsidian_scan import NoteChunk
from idea_bot.services.ollama_intent import OllamaIdeaModel
from idea_bot.services.semantic_search import SearchHit


class NoteSearchTest(TestCase):
    def setUp(self) -> None:
        """Готовит кандидатов с одним событием и одним непохожим контекстом."""
        self.find = Mock()
        self.sources = Mock(vault_identity="/vault")
        self.sources.has_markdown.return_value = True
        self.review = Mock()
        self.search = NoteSearch(self.find, self.sources, self.review)
        self.request = SearchRequest(query="Когда я последний раз общался со Светой?")
        self.find.search.return_value = [
            SearchHit("Заметка о свете", NoteChunk("Лампы.md", (), "Купить новые лампы.", 1, 1, 0, 19), 0.1),
            SearchHit("Дневник", NoteChunk(
                "Дневник/2026-12-05.md", (), "# Дневник\r\n\r\nМы со Светой созвонились вечером.",
                7, 9, 0, 45,
            ), 0.2),
        ]

    def test_shows_only_verified_quote_and_literal_answer(self) -> None:
        """Отбрасывает выдуманную цитату и привязывает дату к подтверждённому событию."""
        self.request = SearchRequest(query="В какой день мы со Светой созвонились?")
        self.review.return_value = EvidenceReview(matches=(
            EvidenceQuote(source=1, quote="Мы со Светой созвонились вечером."),
            EvidenceQuote(source=9, quote="Неизвестный фрагмент."),
            EvidenceQuote(source=2, quote="Мы со Светой созвонились вечером."),
        ), answer=EvidenceAnswer(source=2, text="2026-12-05"))
        result = self.search.run(self.request)
        self.assertEqual(result.kind, "found")
        self.assertEqual(result.answer, "2026-12-05")
        excerpt, = result.excerpts
        self.assertEqual((excerpt.path, excerpt.start_line, excerpt.end_line), ("Дневник/2026-12-05.md", 9, 9))
        self.assertEqual(excerpt.text, "Мы со Светой созвонились вечером.")
        self.review.return_value.answer = EvidenceAnswer(source=2, text="2026-12-09")
        self.assertIsNone(self.search.run(self.request).answer)

    def test_orders_confirmed_event_dates_and_excludes_plans_and_negation(self) -> None:
        """Для последнего события сортирует даты и проверяет предложения вокруг цитат."""
        records = (
            ("2026-12-02", "Мы со Светой встретились на кофе.", "Мы со Светой встретились на кофе."),
            ("2026-12-08", "Нужно будет написать Свете.", "написать Свете."),
            ("2026-12-07", "Сегодня не созванивались со Светой.", "созванивались со Светой."),
            ("2026-12-06", "Мы со Светой созвонились вечером. Хочу поговорить ещё раз.", "созвонились вечером."),
        )
        self.find.search.return_value = [
            SearchHit("Дневник", NoteChunk(f"{day}.md", (), text, 1, 1, 0, len(text)), 0.1)
            for day, text, _ in records
        ]
        self.review.return_value = EvidenceReview(matches=tuple(
            EvidenceQuote(source=number, quote=quote)
            for number, (_, _, quote) in enumerate(records, 1)
        ))
        result = self.search.run(self.request)
        self.assertEqual(result.answer, "2026-12-06")
        self.assertEqual([item.path for item in result.excerpts], ["2026-12-06.md", "2026-12-02.md"])
        self.review.return_value = EvidenceReview(matches=(
            EvidenceQuote(source=1, quote="Мы со Светой встретились на кофе."),
        ))
        self.find.search.return_value = [
            SearchHit("Заметка", NoteChunk("Без даты.md", (), records[0][1], 1, 1, 0, len(records[0][1])), 0.1)
        ]
        result = self.search.run(self.request)
        self.assertIsNone(result.answer)
        self.assertIn("не удалось подтвердить точную дату", result.detail)

    def test_does_not_show_nearest_notes_without_confirmed_evidence(self) -> None:
        """Пустая проверка и сбой модели исключают выдачу случайных кандидатов."""
        self.review.return_value = EvidenceReview(matches=())
        self.assertEqual(self.search.run(self.request).kind, "empty")
        self.review.side_effect = EvidenceModelError("Проверка недоступна.")
        result = self.search.run(self.request)
        self.assertEqual((result.kind, result.excerpts), ("unavailable", ()))

    def test_comparison_excludes_new_note_and_does_not_confirm_implementation_from_a_plan(self) -> None:
        """Убирает новую заметку до запроса к модели и сохраняет подтверждённое сравнение."""
        notes = [
            ("Новая.md", "Автоматизировать выгрузку и добавить еженедельное расписание."),
            ("План.md", "Хочу написать скрипт выгрузки файлов."),
            ("Журнал.md", "Написал скрипт выгрузки файлов."),
        ]
        self.find.search.return_value = [
            SearchHit(path, NoteChunk(path, (), quote, 1, 1, 0, len(quote)), 0.1) for path, quote in notes
        ]
        self.review.return_value = EvidenceReview(matches=(
            EvidenceQuote(source=1, quote=notes[1][1], finding="implemented", stance="confirmed",
                          overlap="Выгрузка файлов", difference="Еженедельное расписание"),
            EvidenceQuote(source=2, quote="написал скрипт выгрузки файлов.", finding="implemented", stance="confirmed",
                          overlap="Готовая выгрузка файлов", difference="Еженедельное расписание"),
            EvidenceQuote(source=1, quote="Выдуманная реализация", overlap="Ложное совпадение"),
        ))
        result = self.search.run(SearchRequest(query=notes[0][1], compare=True, exclude_path=notes[0][0]))
        request = self.review.call_args.args[0]
        self.assertTrue(request.compare)
        self.assertEqual([item.path for item in request.candidates], ["План.md", "Журнал.md"])
        self.assertEqual(
            [(item.path, item.stance, item.difference) for item in result.excerpts],
            [("План.md", "uncertain", "Еженедельное расписание"), ("Журнал.md", "confirmed", "Еженедельное расписание")],
        )
        self.assertEqual(result.excerpts[1].text, notes[2][1])

    def test_bounds_retrieval_review_excerpt_and_reply_size(self) -> None:
        """Ограничивает набор кандидатов, текст для модели и количество цитат."""
        self.request = SearchRequest(query="Заметки о плавании")
        quote = "Основной факт о плавании."
        text = quote + " Деталь." * 70
        self.find.search.return_value = [
            SearchHit("Заметка", NoteChunk(f"Заметка {number}.md", (), text, 1, 1, 0, len(text)), 0.1)
            for number in range(8)
        ]
        self.review.return_value = EvidenceReview(matches=tuple(
            EvidenceQuote(source=number, quote=quote) for number in range(1, 9)
        ))
        result = self.search.run(self.request)
        self.find.search.assert_called_once_with(
            self.request.query, limit=6, vault="/vault", related_limit=2, lexical=True, exclude_path=None,
        )
        candidates = self.review.call_args.args[0].candidates
        self.assertEqual(len(candidates), 8)
        self.assertTrue(all(len(item.text) <= 400 for item in candidates))
        self.assertEqual(len(result.excerpts), 3)

    def test_comparison_proof_stays_with_the_matching_clause(self) -> None:
        """Реализация другой функции не доказывает реализацию сравниваемой идеи."""
        text = "Я обсуждал очередь задач, а вход по SSO уже реализовал."
        self.find.search.return_value = [
            SearchHit("Заметка", NoteChunk("Заметка.md", (), text, 1, 1, 0, len(text)), 0.1),
        ]
        self.review.return_value = EvidenceReview(matches=(
            EvidenceQuote(source=1, quote="Я обсуждал очередь задач", overlap="Очередь задач"),
        ))
        result = self.search.run(SearchRequest(query="Добавить очередь задач", compare=True))
        excerpt, = result.excerpts
        self.assertNotEqual((excerpt.finding, excerpt.stance), ("implemented", "confirmed"))
        self.assertNotIn("SSO", excerpt.text)

    def test_conflict_keeps_denial_when_it_is_ranked_fourth(self) -> None:
        """Оставляет место отрицанию реализации после трёх подтверждений."""
        texts = ["Реализовал очередь задач."] * 3 + ["Я ещё не реализовал очередь задач."]
        self.find.search.return_value = [
            SearchHit(str(index), NoteChunk(f"{index}.md", (), text, 1, 1, 0, len(text)), 0.1)
            for index, text in enumerate(texts)
        ]
        self.review.return_value = EvidenceReview(matches=tuple(
            EvidenceQuote(source=index, quote=text, finding="implemented", stance=stance)
            for index, (text, stance) in enumerate(zip(texts, ("confirmed", "confirmed", "confirmed", "denied")), 1)
        ))
        result = self.search.run(SearchRequest(query="Реализовал ли я очередь задач?", history=True))
        finding, = result.findings
        self.assertEqual(finding.status, "conflicting")
        self.assertEqual({result.excerpts[number - 1].stance for number in finding.sources}, {"confirmed", "denied"})
        self.assertEqual(len(result.excerpts), 3)

    def test_full_comparison_quote_keeps_conjoined_actions_with_their_topics(self) -> None:
        """Полная цитата с «и» подтверждает только выполнение по нужной теме."""
        quote = "Я обсуждал очередь задач и вход по SSO уже реализовал."
        self.find.search.return_value = [
            SearchHit("Заметка", NoteChunk("Заметка.md", (), quote, 1, 1, 0, len(quote)), 0.1),
        ]
        for query, overlap, expected in (
            ("Добавить очередь задач", "Очередь задач", False),
            ("Добавить вход по SSO", "Вход по SSO", True),
        ):
            with self.subTest(query=query):
                self.review.return_value = EvidenceReview(matches=(
                    EvidenceQuote(source=1, quote=quote, overlap=overlap, finding="discussed", stance="confirmed"),
                ))
                excerpt, = self.search.run(SearchRequest(query=query, compare=True)).excerpts
                self.assertEqual((excerpt.finding, excerpt.stance) == ("implemented", "confirmed"), expected)

    def test_findings_distinguish_discussion_trial_use_and_implementation(self) -> None:
        """Привязывает каждое действие к своей цитате и не выводит реализацию из применения."""
        records = (
            ("discussed", "Обсудили автоматический экспорт на встрече."),
            ("attempted", "Попробовал автоматический экспорт, но тест упал."),
            ("applied", "Применял готовый экспорт в еженедельных отчётах."),
            ("implemented", "Реализовал автоматический экспорт и проверил результат."),
        )
        self.find.search.return_value = [
            SearchHit("Проект", NoteChunk("Проект.md", (), quote, line, line, 0, len(quote)), 0.1)
            for line, (_, quote) in enumerate(records, 1)
        ]
        matches = tuple(
            EvidenceQuote(source=number, quote=quote, finding=kind, stance="confirmed")
            for number, (kind, quote) in enumerate(records, 1)
        )
        self.review.return_value = EvidenceReview(matches=matches[:3])
        request = SearchRequest(query="Реализовал ли я автоматический экспорт?")
        result = self.search.run(request)
        self.assertEqual(
            [(item.kind, item.status, item.sources) for item in result.findings],
            [
                ("discussed", "confirmed", (1,)), ("attempted", "confirmed", (2,)),
                ("applied", "confirmed", (3,)), ("implemented", "uncertain", ()),
            ],
        )
        self.review.return_value = EvidenceReview(matches=matches[-1:])
        finding, = self.search.run(request).findings
        self.assertEqual((finding.kind, finding.status, finding.sources), ("implemented", "confirmed", (1,)))

    def test_does_not_confirm_a_plan_or_hide_a_contradictory_source(self) -> None:
        """Проверяет целое предложение и связывает противоречие с обеими цитатами."""
        notes = (
            ("План.md", "Решил реализовать экспорт в следующем спринте."),
            ("Отчёт.md", "Реализовал экспорт в этой версии."),
            ("Проверка.md", "В этой версии ещё не реализовал экспорт."),
            ("Коллега.md", "Коллега реализовал экспорт в своём проекте."),
        )
        self.find.search.return_value = [
            SearchHit(path, NoteChunk(path, (), quote, 1, 1, 0, len(quote)), 0.1)
            for path, quote in notes
        ]
        request = SearchRequest(query="Реализовал ли я экспорт?")
        plan = EvidenceQuote(source=1, quote="реализовать экспорт", finding="implemented", stance="confirmed")
        unsupported_denial = EvidenceQuote(source=4, quote=notes[3][1], finding="implemented", stance="denied")
        self.review.return_value = EvidenceReview(matches=(plan, unsupported_denial))
        result = self.search.run(request)
        self.assertEqual(result.findings[0].status, "uncertain")
        self.assertEqual(result.excerpts[0].text, notes[0][1])
        self.assertEqual(len(result.excerpts), 1)

        confirmed = EvidenceQuote(source=2, quote=notes[1][1], finding="implemented", stance="confirmed")
        denied = EvidenceQuote(source=2, quote="реализовал экспорт.", finding="implemented", stance="denied")
        self.review.return_value = EvidenceReview(
            matches=(plan, confirmed, denied), answer=EvidenceAnswer(source=2, text="Реализовал экспорт"),
        )
        result = self.search.run(request)
        self.assertEqual((result.findings[0].status, result.findings[0].sources), ("conflicting", (1, 2)))
        self.assertEqual([item.text for item in result.excerpts[:2]], [notes[1][1], notes[2][1]])
        self.assertIsNone(result.answer)


class EvidenceDeadlineTest(TestCase):
    def test_ollama_reports_separate_timeout_and_generation_limit(self) -> None:
        """Передаёт лимиты и различает тайм-аут и остановку на лимите ответа."""
        with patch("idea_bot.services.ollama_intent.Client") as create_client:
            model = OllamaIdeaModel("http://127.0.0.1:11434", "qwen3:4b-instruct")
            request = EvidenceRequest(query="Тест", candidates=())
            client = create_client.return_value
            client.chat.side_effect = ReadTimeout("no evidence response")
            with self.assertRaisesRegex(EvidenceModelError, "Истекло время проверки фрагментов"):
                model.review_evidence(request)
            timeout = create_client.call_args.kwargs["timeout"]
            self.assertEqual((timeout.connect, timeout.read), (3.0, 15.0))
            self.assertEqual(client.chat.call_args.kwargs["options"]["num_predict"], 320)

            client.chat.side_effect = None
            client.chat.return_value = SimpleNamespace(done_reason="length")
            with self.assertRaisesRegex(EvidenceModelError, "лимита ответа"):
                model.review_evidence(request)
