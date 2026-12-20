from datetime import datetime
from pathlib import Path

from matcher.data_gen import generate_dataset, write_dataset

SAVED_DATA = Path(__file__).parent.parent / "data" / "synthetic"


def test_same_seed_gives_same_data():
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=42)
    assert run1 == run2


def test_different_seed_gives_different_data():
    assert generate_dataset(seed=42) != generate_dataset(seed=7)


def test_files_are_byte_identical(tmp_path):
    write_dataset(generate_dataset(seed=42), tmp_path / "a")
    write_dataset(generate_dataset(seed=42), tmp_path / "b")
    for name in ["candidates", "jobs", "outcomes"]:
        file_a = tmp_path / "a" / f"{name}.jsonl"
        file_b = tmp_path / "b" / f"{name}.jsonl"
        assert file_a.read_bytes() == file_b.read_bytes()


def test_matches_the_saved_files(tmp_path):
    # The saved files came from another run, so this checks across machines too
    write_dataset(generate_dataset(seed=42), tmp_path)
    for name in ["candidates", "jobs", "outcomes"]:
        new_file = tmp_path / f"{name}.jsonl"
        saved_file = SAVED_DATA / f"{name}.jsonl"
        assert new_file.read_bytes() == saved_file.read_bytes()


def test_row_counts():
    data = generate_dataset(seed=42)
    assert len(data["candidates"]) == 300
    assert len(data["jobs"]) == 60
    assert len(data["outcomes"]) == 1200


def test_outcomes_are_valid():
    data = generate_dataset(seed=42)
    candidate_ids = [c["candidate_id"] for c in data["candidates"]]
    posted = {j["job_id"]: j["created_at"] for j in data["jobs"]}
    for outcome in data["outcomes"]:
        assert outcome["candidate_id"] in candidate_ids
        assert outcome["applied_at"] > posted[outcome["job_id"]]
        assert outcome["shortlisted"] in (0, 1)


def test_outcomes_span_six_months():
    outcomes = generate_dataset(seed=42)["outcomes"]
    times = [datetime.fromisoformat(o["applied_at"]) for o in outcomes]
    assert 150 <= (max(times) - min(times)).days <= 180


def test_data_is_messy():
    candidates = generate_dataset(seed=42)["candidates"]
    skills = [s for c in candidates for s in c["raw_skills"]]
    assert "python " in skills
    assert "NodeJS" in skills
    assert any(c["raw_skills"] == [] for c in candidates)
