from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from faster_whisper import WhisperModel


class TranscriptionError(Exception):
    """Возникает, когда модель или аудиофайл недоступны для расшифровки."""


class VoiceTranscriber(Protocol):
    """Принимает путь к локальному голосовому и возвращает распознанный текст."""

    def transcribe(self, audio_path: Path) -> str:
        """Расшифровывает аудио или возвращает пустую строку, если речи нет."""
        ...


class WhisperTranscriber:
    """Распознаёт русскую речь на CPU с помощью локальной модели Whisper."""

    def __init__(self, model_directory: Path) -> None:
        """Хранит путь к весам и откладывает загрузку модели до первого запроса."""
        self._model_directory = model_directory
        self._model: WhisperModel | None = None
        self._model_lock = Lock()

    def transcribe(self, audio_path: Path) -> str:
        """Возвращает распознанную русскую речь или пустую строку при её отсутствии."""
        try:
            with self._model_lock:
                if self._model is None:
                    self._model = self._load_model()
                model = self._model

            segments, _ = model.transcribe(
                str(audio_path),
                language="ru",
                beam_size=5,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=True,
            )
            return "".join(segment.text for segment in segments).strip()
        except TranscriptionError:
            raise
        except Exception as error:
            raise TranscriptionError("Не удалось загрузить модель или распознать речь.") from error

    def _load_model(self) -> WhisperModel:
        """Проверяет комплект файлов модели и загружает его без сетевого запроса."""
        model_directory = self._model_directory.expanduser().absolute()
        for filename in ("config.json", "model.bin", "tokenizer.json"):
            if not (model_directory / filename).is_file():
                raise TranscriptionError(f"В локальной модели Whisper не найден {filename}.")

        from onnxruntime import disable_telemetry_events
        from faster_whisper import WhisperModel

        disable_telemetry_events()
        return WhisperModel(
            str(model_directory),
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            local_files_only=True,
        )
