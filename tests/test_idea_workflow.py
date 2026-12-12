from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call

from langgraph.checkpoint.memory import InMemorySaver

from idea_bot.repositories.markdown import MarkdownRepository
from idea_bot.services.idea_workflow import (
    IdeaInput,
    IdeaWorkflow,
    IdeaModel,
    IntentDecision,
    IntentModelError,
    IntentRequest,
    RevisionRequest,
    RevisionResult,
)
from idea_bot.services.note_search import NoteSearchResult, SearchRequest
from idea_bot.services.save_idea import TitleModelError, TitleResult


class IdeaWorkflowTest(TestCase):
    def test_explicit_search_uses_quote_and_open_draft_without_changing_them(self) -> None:
        """Передаёт тему из ответа в поиск и восстанавливает результат из контрольной точки."""
        self.classifier.classify.return_value = IntentDecision(intent="idea")
        self.classifier.revise.return_value = RevisionResult(edited_text="Плавать каждую среду.")
        search = Mock(return_value=NoteSearchResult(kind="empty"))
        graph = IdeaWorkflow(self.repository, self.classifier, checkpointer=InMemorySaver(), search=search)
        original = "Плавать по средам"
        draft = graph.run(IdeaInput(text=original, source_id="idea", from_voice=False))
        question = "Я уже делал что-то подобное?"
        request = IdeaInput(text=question, source_id="reply", from_voice=False)
        response = graph.run(request, reply_to="idea")
        self.assertEqual(response.search.kind, "empty")
        self.assertEqual(graph.resume("reply"), response)
        self.assertEqual(graph.resume("idea"), draft)
        response = graph.run(IdeaInput(text="/search", source_id="quoted", from_voice=False, quoted_text=original))
        self.assertEqual(response.search.kind, "empty")
        self.assertEqual(search.call_args_list, [
            call(SearchRequest(query=original, compare=True)),
            call(SearchRequest(query=original, history=True)), call(SearchRequest(query=original)),
        ])
        self.repository.save.assert_not_called()

    def test_natural_history_question_uses_original_text_and_free_idea_stays_draft(self) -> None:
        """Различает вопрос о своих записях и сравнение свободной идеи перед записью."""
        self.classifier.classify.return_value = IntentDecision(intent="search")
        search = Mock(return_value=NoteSearchResult(kind="empty"))
        graph = IdeaWorkflow(self.repository, self.classifier, search=search)
        question = "Какое качество сна у меня было вчера?"
        result = graph.run(IdeaInput(text=question, source_id="voice", from_voice=True))
        self.assertEqual(result.search.kind, "empty")
        search.assert_called_once_with(SearchRequest(query=question))
        free = graph.run(IdeaInput(text="У меня идея чаще плавать", source_id="free", from_voice=False))
        self.assertEqual(free.kind, "draft")
        self.assertEqual(search.call_args_list[-1], call(SearchRequest(query="У меня идея чаще плавать", compare=True)))
        self.repository.save.assert_not_called()

    def test_personal_question_goes_to_search_even_if_classifier_would_make_a_draft(self) -> None:
        """Направляет вопрос о прошлом в поиск без вызова классификатора."""
        self.classifier.classify.return_value = IntentDecision(intent="unclear")
        search = Mock(return_value=NoteSearchResult(kind="empty"))
        graph = IdeaWorkflow(self.repository, self.classifier, search=search)
        question = "Когда я последний раз общался со Светой?"
        result = graph.run(IdeaInput(text=question, source_id="history", from_voice=False))
        self.assertEqual(result.kind, "search")
        search.assert_called_once_with(SearchRequest(query=question))
        self.classifier.classify.assert_not_called()
        self.repository.save.assert_not_called()
        stage_question = "Реализовал ли я автоматический экспорт?"
        result = graph.run(IdeaInput(text=stage_question, source_id="stage", from_voice=False))
        self.assertEqual(result.kind, "search")
        self.assertEqual(search.call_args, call(SearchRequest(query=stage_question)))
        self.classifier.classify.assert_not_called()
        unrelated = graph.run(IdeaInput(text="Когда открывается бассейн?", source_id="generic", from_voice=False))
        self.assertEqual(unrelated.kind, "ignore")

    def test_voice_cancellation_and_negation_inside_idea(self) -> None:
        """Отличает отмену команды от отрицания в содержании заметки."""
        cancelled = self.graph.run(IdeaInput(
            text="Запиши идею, проводить созвоны во вторник. Нет, ничего не сохраняй",
            source_id="123:42:50", from_voice=True,
        ))
        self.assertEqual(cancelled.kind, "ignore")
        self.assertFalse(list(self.notes.iterdir()))
        result = self.graph.run(IdeaInput(
            text="Запиши идею: не проводить созвоны по пятницам",
            source_id="123:42:51", from_voice=True,
        ))
        self.assertEqual(result.path.read_text(encoding="utf-8"), "не проводить созвоны по пятницам")

    def test_explicit_obsidian_verbs_keep_negation_and_doubt_guard(self) -> None:
        """Принимает явные поручения и оставляет сомнения и отрицания черновиками."""
        for number, (prefix, kind) in enumerate((
            ("Зафиксируй в Obsidian", "saved"), ("Занеси в Obsidian", "saved"),
            ("Не фиксируй в Obsidian", "draft"), ("Не заноси в Obsidian", "draft"),
            ("Стоит ли зафиксировать в Obsidian", "draft"),
        )):
            idea = "Плавать вечером"
            self.classifier.classify.return_value = IntentDecision(intent="save", idea_text=idea)
            reply = self.graph.run(IdeaInput(text=f"{prefix}: {idea}", source_id=str(number), from_voice=False))
            self.assertEqual(reply.kind, kind, prefix)

    def setUp(self) -> None:
        """Собирает настоящий граф с временным хранилищем и управляемым ответом модели."""
        root = Path(self.enterContext(TemporaryDirectory()))
        self.notes = root / "notes"
        self.notes.mkdir()
        self.classifier = Mock(spec=IdeaModel)
        self.classifier.propose_title.return_value = TitleResult(title="Идея")
        notes = MarkdownRepository(self.notes)
        self.repository = Mock(spec=MarkdownRepository)
        self.repository.save.side_effect = lambda title, text, **_: notes.save(title, text)
        self.graph = IdeaWorkflow(self.repository, self.classifier)

    def test_explicit_command_saves_with_unavailable_model(self) -> None:
        """Сохраняет точную команду с запасным названием и без дублей."""
        self.classifier.propose_title.side_effect = TitleModelError("Модель недоступна.")
        self.graph = IdeaWorkflow(self.repository, self.classifier, checkpointer=InMemorySaver())
        text = "Проверить расписание.\n\nПотом записаться.\n"
        request = IdeaInput(text=f"Запиши идею: {text}", source_id="123:42:1", from_voice=False)
        with self.assertLogs("idea_bot.services.save_idea", level="WARNING"):
            first = self.graph.run(request)
            self.assertEqual(self.graph.run(request), first)
        self.assertEqual(first.kind, "saved")
        self.assertEqual(first.path.name, "Проверить расписание.md")
        self.assertEqual(list(self.notes.iterdir()), [first.path])
        self.assertEqual(first.path.read_text(encoding="utf-8"), text)
        self.classifier.classify.assert_not_called()

    def test_semantic_save_uses_original_body(self) -> None:
        """Сохраняет дословный текст по явной просьбе с обеих сторон идеи."""
        idea = "Записаться в бассейн. Купить очки."
        self.classifier.classify.return_value = IntentDecision(intent="save", idea_text=idea.lower())
        samples = (
            f"Заведи отдельную заметку: {idea}",
            f"{idea} Сохрани это в Obsidian.",
        )
        for number, sample in enumerate(samples):
            with self.subTest(sample=sample):
                result = self.graph.run(IdeaInput(
                    text=sample, source_id=f"123:42:{number}", from_voice=False
                ))
                self.assertEqual(result.kind, "saved")
                self.assertEqual(result.path.read_text(encoding="utf-8"), idea)
                self.classifier.classify.assert_called_with(IntentRequest(text=sample))

        self.assertEqual(len(list(self.notes.iterdir())), 2)

    def test_invalid_automatic_save_shows_the_original_as_draft(self) -> None:
        """Проверяет отказ от перезаписи содержания, отрицание и неявную просьбу."""
        samples = (
            ("Заведи заметку: Пойти плавать.", "Начать плавать каждый день"),
            ("У меня идея: Пойти плавать.", "Пойти плавать."),
            ("У меня идея: создать заметку про плавание.", "про плавание."),
            ("Не сохраняй идею: Пойти плавать.", "Пойти плавать."),
            ("Стоит ли сохранить идею: Пойти плавать?", "Пойти плавать?"),
            ("Сохрани идею: Пойти плавать.", "ти плавать."),
        )
        for number, (text, idea) in enumerate(samples):
            with self.subTest(text=text):
                self.classifier.classify.return_value = IntentDecision(intent="save", idea_text=idea)
                result = self.graph.run(IdeaInput(
                    text=text, source_id=f"123:42:{number}", from_voice=False
                ))
                self.assertEqual(result.kind, "draft")
                self.assertEqual(result.draft.original, text)
                self.assertIsNone(result.draft.revision)
        self.assertFalse(list(self.notes.iterdir()))

    def test_preview_edit_and_clarification_do_not_write(self) -> None:
        """Проверяет черновик, предложенную редакцию и один уточняющий вопрос."""
        request = IdeaInput(text="Пойти плавать", source_id="123:42:1", from_voice=True)
        self.classifier.revise.return_value = RevisionResult(edited_text="Начать ходить в бассейн")
        for intent, revision in (("idea", "Начать ходить в бассейн"), ("unclear", None)):
            with self.subTest(intent=intent):
                self.classifier.classify.return_value = IntentDecision(intent=intent)
                result = self.graph.run(request)
                self.assertEqual(result.kind, "draft")
                self.assertEqual(result.draft.original, request["text"])
                self.assertEqual(result.draft.revision, revision)

        self.classifier.classify.return_value = IntentDecision(
            intent="clarify", question="Когда ходить? И как часто?"
        )
        result = self.graph.run(request)
        self.assertEqual((result.kind, result.text), ("question", "Когда ходить?"))

        self.classifier.classify.return_value = IntentDecision(intent="edit")
        self.classifier.revise.reset_mock()
        result = self.graph.run({**request, "text": "Переформулируй: Пойти плавать"})
        self.assertEqual(result.kind, "draft")
        self.assertEqual(result.draft.original, "Пойти плавать")
        self.assertEqual(result.draft.revision, "Начать ходить в бассейн")
        self.classifier.revise.assert_called_once_with(RevisionRequest(text="Пойти плавать"))

        result = self.graph.run({**request, "text": "Переформулируй мою идею"})
        self.assertEqual((result.kind, result.text), ("question", "Какой текст нужно отредактировать?"))

        self.classifier.classify.side_effect = IntentModelError("Модель недоступна.")
        with self.assertLogs("idea_bot.services.idea_workflow", level="WARNING"):
            self.assertEqual(self.graph.run(request).kind, "draft")

        result = self.graph.run({**request, "text": "Заведи отдельную заметку"})
        self.assertEqual((result.kind, result.text), ("question", "Что именно записать в заметку?"))
        self.assertFalse(list(self.notes.iterdir()))
