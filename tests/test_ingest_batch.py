"""Batch ingestion against a real Postgres, with a stand-in for the STT service.

Runs only when TEST_DATABASE_URL names a throwaway database: its tables are
dropped and recreated.
"""

import os
from datetime import date
from pathlib import Path
from unittest import mock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import database
from app.models import (
    Base,
    ContentItem,
    ContentSource,
    Taxonomy,
    Transcript,
)
from app.services import database_service
from app.services.database_service import DatabaseService
from app.services.ingestion_service import IngestionService


AUDIO = str(Path(__file__).parents[1] / "test" / "testAssets" / "audio.mp3")
URL = os.getenv("TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")


@pytest.mark.parametrize(
    "words,seconds,status",
    [
        (1400, 600, "transcribed"),
        (100, 600, "needs_review"),
        (0, None, "needs_review"),
        (100, None, "transcribed"),
    ],
)
def test_status_for(words, seconds, status):
    assert DatabaseService._status_for(words, seconds) == status


@pytest.fixture
def session(monkeypatch, tmp_path):
    engine = create_engine(URL)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(database, "_engine", engine)
    monkeypatch.setattr(database, "_SessionLocal", factory)
    monkeypatch.setattr(database_service, "_database_service", None)
    monkeypatch.chdir(tmp_path)
    with factory() as s:
        yield s
    engine.dispose()


def _queue(session, **fields):
    source = ContentSource(
        name="Test Channel", slug="test-channel", source_type="youtube"
    )
    session.add(source)
    session.flush()
    item = ContentItem(
        source_id=source.id,
        external_id="abc",
        title="A Talk",
        content_type="audio",
        url=AUDIO,
        status="queued",
        **fields,
    )
    session.add(item)
    session.commit()
    return item


def _run(text, conference=None):
    def transcribe(transcript):
        transcript.outputs["raw"] = text
        transcript.source.conference = conference

    service = mock.MagicMock()
    service.transcribe.side_effect = transcribe
    with mock.patch(
        "app.services.factory.get_asr_service", return_value=service
    ):
        return IngestionService().run_batch(scan=False, correct=False)[
            "transcribe"
        ]


@needs_db
def test_batch_saves_metadata(session):
    item = _queue(session, event_date=date(2025, 5, 1))
    result = _run("word " * 5000, conference="TABConf 7")
    assert result == {"transcribed": 1, "needs_review": 0, "errors": []}

    session.refresh(item)
    assert item.status == "transcribed"
    assert item.event_date == date(2025, 5, 1)
    assert session.get(Taxonomy, item.event_id).slug == "tabconf-7"
    saved = session.query(Transcript).filter_by(content_item_id=item.id).one()
    assert saved.word_count == 5000
    assert saved.duration_seconds > 0
    assert saved.stt_model


@needs_db
def test_short_text_needs_review_then_new_version(session):
    item = _queue(session)
    assert _run("two words")["needs_review"] == 1

    session.refresh(item)
    assert item.status == "needs_review"
    item.status = "queued"
    session.commit()
    assert _run("word " * 5000)["transcribed"] == 1
    versions = (
        session.query(Transcript)
        .filter_by(content_item_id=item.id)
        .order_by(Transcript.version)
        .all()
    )
    assert [(t.version, t.is_current) for t in versions] == [
        (1, False),
        (2, True),
    ]


@needs_db
def test_failed_item_is_marked_failed(session, monkeypatch):
    item = _queue(session)
    monkeypatch.setattr(
        "app.transcription.settings.config",
        {"pipeline_max_retries": 1, "pipeline_retry_delay_seconds": 0},
    )
    service = mock.MagicMock()
    service.transcribe.side_effect = RuntimeError("STT is down")
    with mock.patch(
        "app.services.factory.get_asr_service", return_value=service
    ):
        result = IngestionService().run_batch(scan=False, correct=False)
    assert len(result["transcribe"]["errors"]) == 1
    session.refresh(item)
    assert item.status == "failed"


def test_ingestion_uses_configured_whisper_model(monkeypatch):
    monkeypatch.setattr("app.config.settings.config", {"model": "small.en"})
    item = {"id": "1", "external_id": "abc", "url": AUDIO}
    service = IngestionService()
    service._db = mock.MagicMock()
    with mock.patch("app.transcription.Transcription") as transcription:
        service._transcribe_item(item, correct=False, summarize=False)
    assert transcription.call_args.kwargs["model"] == "small.en"
    with mock.patch("requests.post") as post:
        service._submit_to_pipeline(item)
    assert post.call_args.kwargs["data"]["model"] == "small.en"
