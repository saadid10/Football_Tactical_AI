"""Synthetic, network-free checks for the Azure corpus bootstrap contract."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import pytest

from deployment.azure import bootstrap_public_data as public_data
from deployment.azure import data_inventory
from deployment.azure.data_inventory import inspect_data


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture
def synthetic_manifests(tmp_path: Path, monkeypatch) -> tuple[Path, dict[str, bytes]]:
    payloads = {
        "data/corpora/wc_2022/matches/43/106.json": b"[]",
        "data/corpora/wc_2022/events/1.json": b"[1]",
        "data/corpora/wc_2022/three-sixty/1.json": b"[2]",
        "data/corpora/epl_2015_16/matches/2/27.json": b"[] ",
        "data/corpora/epl_2015_16/events/2.json": b"[3]",
        "open-data/data/competitions.json": b"[]\n",
    }
    for group, match_id, event_sha, catalogue_sha in (
        ("wc_2022", "1", _sha(payloads["data/corpora/wc_2022/events/1.json"]), _sha(b"[]")),
        ("epl_2015_16", "2", _sha(payloads["data/corpora/epl_2015_16/events/2.json"]), _sha(b"[] ")),
    ):
        report = tmp_path / "reports" / group
        report.mkdir(parents=True)
        record = {"events_sha256" if group == "wc_2022" else "sha256": event_sha}
        if group == "wc_2022":
            record.update({"has_360": True, "three_sixty_sha256": _sha(b"[2]")})
        (report / "corpus_manifest.json").write_text(
            json.dumps(
                {
                    "source": {"commit": "a" * 40},
                    "catalogue_sha256": catalogue_sha,
                    "files": {match_id: record},
                }
            ),
            encoding="utf-8",
        )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "data_sources.json").write_text(
        json.dumps(
            {
                "sources": [
                    {
                        "path": "open-data/data/competitions.json",
                        "url": "https://example.test/competitions.json",
                        "sha256": _sha(b"[]\n"),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(public_data, "APPROVED_URLS", [item["url"] for item in public_data.expected_files(tmp_path)])
    return tmp_path, payloads


def test_manifest_counts_and_pinned_urls(synthetic_manifests) -> None:
    root, _ = synthetic_manifests
    files = public_data.expected_files(root)
    assert len(files) == 6
    assert {item["group"] for item in files} == {"wc_2022", "epl_2015_16", "prototype"}
    assert all("/" + "a" * 40 + "/data/" in item["url"] for item in files if item["group"] != "prototype")


def test_fetch_is_explicit_verified_and_idempotent(tmp_path, synthetic_manifests, monkeypatch) -> None:
    manifests, payloads = synthetic_manifests
    destination = tmp_path / "private"
    calls = []

    class Response(io.BytesIO):
        status = 200

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        relative = request.full_url.split("/data/")[-1]
        match = next(item for item in public_data.expected_files(manifests) if item["url"] == request.full_url)
        assert timeout == 90
        assert relative or match
        return Response(payloads[match["path"]])

    monkeypatch.setattr(public_data, "urlopen", fake_urlopen)
    dry = public_data.bootstrap(destination, set(public_data.GROUPS), False, manifests)
    assert dry == {"verified": 0, "missing": 6, "downloaded": 0, "extracted": 0}
    assert not calls
    fetched = public_data.bootstrap(destination, set(public_data.GROUPS), True, manifests)
    assert fetched["downloaded"] == 6
    assert len(calls) == 6
    repeated = public_data.bootstrap(destination, set(public_data.GROUPS), True, manifests)
    assert repeated["verified"] == 6 and repeated["downloaded"] == 0
    assert len(calls) == 6
    target = destination / "data/corpora/wc_2022/events/1.json"
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="not replacing"):
        public_data.bootstrap(destination, {"wc_2022"}, True, manifests)


def test_wrong_download_hash_never_publishes(tmp_path, synthetic_manifests, monkeypatch) -> None:
    manifests, _ = synthetic_manifests

    class Response(io.BytesIO):
        status = 200

    monkeypatch.setattr(public_data, "urlopen", lambda *_args, **_kwargs: Response(b"wrong"))
    destination = tmp_path / "private"
    with pytest.raises(ValueError, match="hash differs"):
        public_data.bootstrap(destination, {"prototype"}, True, manifests)
    assert not (destination / "open-data/data/competitions.json").exists()
    assert not list(destination.rglob(".football-data-*"))


def test_wyscout_zip_extraction_rejects_unsafe_names(tmp_path) -> None:
    archive = tmp_path / "wyscout_data/matches.zip"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("matches_England.json", b"[]")
        output.writestr("../matches_escape.json", b"bad")
        output.writestr("other.json", b"bad")
    assert public_data.restore_wyscout_catalogues(tmp_path) == 1
    assert (tmp_path / "wyscout_data/matches/matches_England.json").read_bytes() == b"[]"
    assert public_data.restore_wyscout_catalogues(tmp_path) == 0
    assert not (tmp_path / "matches_escape.json").exists()
    (tmp_path / "wyscout_data/matches/matches_England.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="corrupt"):
        public_data.restore_wyscout_catalogues(tmp_path)


def test_destination_must_stay_below_private_root(tmp_path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        public_data.destination_path(tmp_path, "../outside.json")


def test_inventory_requires_complete_skillcorner_payload(tmp_path, synthetic_manifests) -> None:
    manifests, _ = synthetic_manifests
    catalogue = tmp_path / "data/corpora/skillcorner_open_data/data/matches.json"
    catalogue.parent.mkdir(parents=True)
    catalogue.write_text('[{"id": 123}]', encoding="utf-8")
    result = inspect_data(tmp_path, reports=manifests / "reports")
    assert result["expected_matches"]["skillcorner_open_data"] == 1
    assert any("123_tracking_extrapolated.jsonl" in path for path in result["missing"])
    tracking = catalogue.parent / "matches/123/123_tracking_extrapolated.jsonl"
    tracking.parent.mkdir(parents=True)
    tracking.write_text("version https://git-lfs.github.com/spec/v1", encoding="utf-8")
    result = inspect_data(tmp_path, reports=manifests / "reports")
    assert "data/corpora/skillcorner_open_data/data/matches/123/123_tracking_extrapolated.jsonl" in result["corrupt"]


def test_inventory_deep_hashes_detect_corruption(tmp_path, synthetic_manifests, monkeypatch) -> None:
    manifests, payloads = synthetic_manifests
    monkeypatch.setattr(data_inventory, "ROOT", manifests)
    for relative, payload in payloads.items():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    result = inspect_data(tmp_path, reports=manifests / "reports", deep=True)
    assert result["expected_matches"]["wc_2022"] == 1
    assert result["expected_matches"]["epl_2015_16"] == 1
    assert "data/corpora/wc_2022/events/1.json" not in result["corrupt"]
    (tmp_path / "data/corpora/wc_2022/events/1.json").write_bytes(b"bad")
    result = inspect_data(tmp_path, reports=manifests / "reports", deep=True)
    assert "data/corpora/wc_2022/events/1.json" in result["corrupt"]


def test_bootstrap_rejects_malformed_manifest_and_non_https(tmp_path, synthetic_manifests) -> None:
    manifests, _ = synthetic_manifests
    path = manifests / "docs/data_sources.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["sources"][0]["url"] = "http://example.test/data.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-HTTPS"):
        public_data.expected_files(manifests)
    document["sources"][0]["url"] = "https://example.test/data.json"
    document["sources"][0]["sha256"] = "wrong"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        public_data.expected_files(manifests)


def test_inventory_cli_reports_missing_and_strict_failure(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        data_inventory,
        "inspect_data",
        lambda *_args, **_kwargs: {"missing": ["data/missing.json"], "corrupt": [], "expected_matches": {"wc_2022": 1}},
    )
    monkeypatch.setattr("sys.argv", ["data_inventory", "--root", str(tmp_path), "--summary", "--strict"])
    assert data_inventory.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert result["missing_count"] == 1
    assert result["missing_examples"] == ["data/missing.json"]
    monkeypatch.setattr("sys.argv", ["data_inventory", "--root", str(tmp_path)])
    assert data_inventory.main() == 0


def test_production_url_allowlist_matches_historical_manifest():
    expected = {item["url"] for item in public_data.expected_files()}
    assert len(expected) == 530
    assert set(public_data.APPROVED_URLS) == expected
    for url in expected:
        assert public_data.approved_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/data.json",
        "https://127.0.0.1/private",
        "https://raw.githubusercontent.com/other/repo/main/data.json",
        "https://example.test/unapproved.json",
    ],
)
def test_unapproved_download_url_is_rejected(url):
    with pytest.raises(ValueError, match="not approved"):
        public_data.approved_url(url)


def test_public_data_redirect_policy():
    handler = public_data.PublicDataRedirectHandler()
    source = public_data.Request("https://ndownloader.figshare.com/files/14464622")
    approved = "https://" + public_data.FIGSHARE_STORAGE + "/figshare-com-storage/14464622/matches.zip?signature=test"
    result = handler.redirect_request(source, None, 302, "Found", {}, approved)
    assert result.full_url == approved

    for url in (
        "https://127.0.0.1/private",
        "http://" + public_data.FIGSHARE_STORAGE + "/figshare-com-storage/14464622/matches.zip",
        "https://" + public_data.FIGSHARE_STORAGE + "/unapproved.zip",
    ):
        with pytest.raises(ValueError, match="redirect is not approved"):
            handler.redirect_request(source, None, 302, "Found", {}, url)
