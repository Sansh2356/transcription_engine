"""Whisper hint, safe LLM correction and placeholder metadata."""

import sys
from types import SimpleNamespace
from unittest import mock

from app.services.correction import CorrectionService
from app.services.metadata_extractor import MetadataExtractorService
from app.services.providers.whisper import BITCOIN_TERMS, WhisperService


# Shaped like Whisper output: one paragraph, no blank lines.
TALK = " ".join(
    f"Then{i} we{i} see{i} how{i} node {i} checks{i} block{i}."
    for i in range(400)
)


def _correct(reply, text=TALK):
    service = CorrectionService(provider="gemma", model="test")
    service._ollama = mock.MagicMock()
    service._ollama.generate.side_effect = lambda model, prompt: {
        "response": reply(
            prompt.split("--- Transcript Start ---")[1]
            .split("--- Transcript End ---")[0]
            .strip()
        )
    }
    transcript = SimpleNamespace(
        source=SimpleNamespace(to_json=dict), outputs={"raw": text}
    )
    service.process(transcript)
    return transcript.outputs["corrected_text"], service._ollama.generate


def test_whisper_gets_title_and_speakers():
    model = mock.MagicMock()
    service = WhisperService("small.en", False, None)
    source = SimpleNamespace(title="Utreexo", speakers=["Davidson Souza"])
    whisper = mock.MagicMock(load_model=lambda name: model)
    with mock.patch.dict(sys.modules, {"whisper": whisper}):
        service.audio_to_text(
            "a.mp3", hint=service._hint(SimpleNamespace(source=source))
        )
    model.transcribe.assert_called_once_with(
        "a.mp3",
        initial_prompt=f"Utreexo. Speaker: Davidson Souza. {BITCOIN_TERMS}",
        carry_initial_prompt=True,
    )
    empty = SimpleNamespace(title=None, speakers=[])
    assert service._hint(SimpleNamespace(source=empty)) == BITCOIN_TERMS


def test_long_paragraph_is_split_without_losing_words():
    split = CorrectionService(provider="gemma", model="test")._split_into_chunks
    for text in (TALK, "word " * 3000, "x" * 12000):
        chunks = split(text)
        assert len(chunks) > 1 and max(map(len, chunks)) <= 5000
        assert "".join("".join(chunks).split()) == "".join(text.split())


def test_small_fixes_are_kept():
    text, generate = _correct(lambda chunk: chunk.replace("node 7 ", "Node 7, "))
    assert "Node 7, checks7" in text
    assert generate.call_count > 1


def test_repeated_or_rewritten_text_is_rejected():
    for reply in (
        lambda chunk: chunk[: len(chunk) // 2] * 2,
        lambda chunk: "Something else entirely. " * (len(chunk) // 20),
    ):
        text, _ = _correct(reply)
        assert text.split() == TALK.split()


def test_placeholder_metadata_is_ignored():
    parse = MetadataExtractorService()._parse_response
    assert parse(
        '{"speakers": ["Name1", "Speaker 2", "Davidson Souza"],'
        ' "conference": "Event Name", "topics": ["Topic1", "Utreexo"]}'
    ) == {
        "speakers": ["Davidson Souza"],
        "conference": "",
        "topics": ["Utreexo"],
    }
