"""Tests for ResearchCampaignStore — JSON persistence for campaign results."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import pytest

from src.research_pipeline.research_campaign_runner import ResearchCampaignResult
from src.research_pipeline.research_campaign_store import ResearchCampaignStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_campaign_result(
    campaign_id: str | None = None,
    created_at: datetime | None = None,
    **overrides,
) -> ResearchCampaignResult:
    defaults = dict(
        campaign_id=campaign_id or str(uuid.uuid4()),
        created_at=created_at or datetime.now(timezone.utc),
        prompt="find robust multi-factor strategies",
        total_iterations=5,
        completed_iterations=4,
        failed_iterations=1,
        best_result=None,
        top_results=[],
        average_score=68.5,
        average_sharpe=0.91,
        errors=["one iteration failed"],
        warnings=["simulated backtest"],
    )
    defaults.update(overrides)
    return ResearchCampaignResult(**defaults)


# ---------------------------------------------------------------------------
# Section A: save / load round-trip
# ---------------------------------------------------------------------------


class TestResearchCampaignStoreSaveLoad:
    def test_save_creates_file(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result()
        path = store.save(result)
        assert path.exists()

    def test_saved_file_named_by_campaign_id(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result()
        path = store.save(result)
        assert path.name == f"{result.campaign_id}.json"

    def test_load_returns_campaign_result(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result()
        store.save(result)
        loaded = store.load(result.campaign_id)
        assert isinstance(loaded, ResearchCampaignResult)

    def test_save_load_preserves_campaign_id(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result()
        store.save(result)
        loaded = store.load(result.campaign_id)
        assert loaded.campaign_id == result.campaign_id

    def test_save_load_preserves_prompt(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result(prompt="find momentum strategies for QQQ")
        store.save(result)
        loaded = store.load(result.campaign_id)
        assert loaded.prompt == "find momentum strategies for QQQ"

    def test_save_load_preserves_counts(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result(
            total_iterations=10, completed_iterations=7, failed_iterations=3
        )
        store.save(result)
        loaded = store.load(result.campaign_id)
        assert loaded.total_iterations == 10
        assert loaded.completed_iterations == 7
        assert loaded.failed_iterations == 3

    def test_save_load_preserves_averages(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result(average_score=72.4, average_sharpe=1.05)
        store.save(result)
        loaded = store.load(result.campaign_id)
        assert abs(loaded.average_score - 72.4) < 0.001
        assert abs(loaded.average_sharpe - 1.05) < 0.001

    def test_save_load_preserves_errors_and_warnings(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result(
            errors=["err1", "err2"], warnings=["warn1"]
        )
        store.save(result)
        loaded = store.load(result.campaign_id)
        assert loaded.errors == ["err1", "err2"]
        assert loaded.warnings == ["warn1"]

    def test_save_load_preserves_created_at(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        ts = datetime(2025, 6, 15, 10, 30, 0, tzinfo=timezone.utc)
        result = _make_campaign_result(created_at=ts)
        store.save(result)
        loaded = store.load(result.campaign_id)
        assert loaded.created_at == ts

    def test_save_load_none_averages(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result(average_score=None, average_sharpe=None)
        store.save(result)
        loaded = store.load(result.campaign_id)
        assert loaded.average_score is None
        assert loaded.average_sharpe is None

    def test_save_overwrites_existing(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        cid = str(uuid.uuid4())
        first = _make_campaign_result(campaign_id=cid, prompt="original prompt")
        second = _make_campaign_result(campaign_id=cid, prompt="updated prompt")
        store.save(first)
        store.save(second)
        loaded = store.load(cid)
        assert loaded.prompt == "updated prompt"

    def test_saved_file_is_valid_json(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result()
        path = store.save(result)
        data = json.loads(path.read_text())
        assert "campaign_id" in data


# ---------------------------------------------------------------------------
# Section B: load — missing / error paths
# ---------------------------------------------------------------------------


class TestResearchCampaignStoreLoadErrors:
    def test_load_missing_raises_file_not_found(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        with pytest.raises(FileNotFoundError):
            store.load("nonexistent-campaign-id")

    def test_load_missing_error_mentions_id(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        missing_id = "missing-campaign-xyz"
        with pytest.raises(FileNotFoundError, match=missing_id):
            store.load(missing_id)


# ---------------------------------------------------------------------------
# Section C: exists
# ---------------------------------------------------------------------------


class TestResearchCampaignStoreExists:
    def test_exists_false_before_save(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        assert store.exists("not-yet-saved") is False

    def test_exists_true_after_save(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result()
        store.save(result)
        assert store.exists(result.campaign_id) is True

    def test_exists_false_for_different_id(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result()
        store.save(result)
        assert store.exists("some-other-id") is False


# ---------------------------------------------------------------------------
# Section D: list_campaigns
# ---------------------------------------------------------------------------


class TestResearchCampaignStoreList:
    def test_list_empty_when_no_files(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        assert store.list_campaigns() == []

    def test_list_returns_all_saved(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        for _ in range(3):
            store.save(_make_campaign_result())
        assert len(store.list_campaigns()) == 3

    def test_list_ordered_by_created_at_ascending(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        ts1 = datetime(2025, 1, 1, tzinfo=timezone.utc)
        ts2 = datetime(2025, 6, 1, tzinfo=timezone.utc)
        ts3 = datetime(2025, 12, 1, tzinfo=timezone.utc)
        store.save(_make_campaign_result(created_at=ts3, prompt="third"))
        store.save(_make_campaign_result(created_at=ts1, prompt="first"))
        store.save(_make_campaign_result(created_at=ts2, prompt="second"))
        campaigns = store.list_campaigns()
        assert [c.prompt for c in campaigns] == ["first", "second", "third"]

    def test_list_skips_corrupt_json(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result()
        store.save(result)
        # Inject a corrupt file
        (tmp_path / "corrupt.json").write_text("{not: valid json}", encoding="utf-8")
        campaigns = store.list_campaigns()
        assert len(campaigns) == 1
        assert campaigns[0].campaign_id == result.campaign_id

    def test_list_skips_unrelated_json(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        result = _make_campaign_result()
        store.save(result)
        # Valid JSON but not a campaign
        (tmp_path / "other.json").write_text('{"foo": "bar"}', encoding="utf-8")
        campaigns = store.list_campaigns()
        assert len(campaigns) == 1

    def test_list_returns_campaign_result_instances(self, tmp_path):
        store = ResearchCampaignStore(root_dir=tmp_path)
        store.save(_make_campaign_result())
        campaigns = store.list_campaigns()
        assert all(isinstance(c, ResearchCampaignResult) for c in campaigns)


# ---------------------------------------------------------------------------
# Section E: root_dir creation
# ---------------------------------------------------------------------------


class TestResearchCampaignStoreInit:
    def test_creates_root_dir_if_absent(self, tmp_path):
        new_dir = tmp_path / "nested" / "campaigns"
        assert not new_dir.exists()
        ResearchCampaignStore(root_dir=new_dir)
        assert new_dir.exists()

    def test_accepts_string_root_dir(self, tmp_path):
        store = ResearchCampaignStore(root_dir=str(tmp_path / "store"))
        result = _make_campaign_result()
        path = store.save(result)
        assert path.exists()
