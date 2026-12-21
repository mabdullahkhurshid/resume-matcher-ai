"""Check that the claims in docs/rfc-001-matching-assistant.md hold."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from matcher.data_gen import SKILLS

ROOT = Path(__file__).parent.parent
RFC = (ROOT / "docs" / "rfc-001-matching-assistant.md").read_text(encoding="utf-8")
DATA = ROOT / "data" / "synthetic"


def clean(skill):
    return " ".join(skill.strip().lower().split())


def load(name):
    return [json.loads(line) for line in open(DATA / f"{name}.jsonl", encoding="utf-8")]


def rfc_json():
    return json.loads(re.search(r"```json\n(.*?)\n```", RFC, re.DOTALL).group(1))


def rfc_aliases():
    """Read the alias table in section 2 into {spelling: canonical}."""
    aliases = {}
    for line in RFC.splitlines():
        cells = line.split("|")
        if len(cells) != 4 or "`" not in cells[1]:
            continue
        spellings = re.findall(r"`([^`]+)`", cells[1])
        canonicals = re.findall(r"`([^`]+)`", cells[2])
        if len(canonicals) == 1:
            canonicals = canonicals * len(spellings)
        if len(canonicals) != len(spellings):
            continue
        for spelling, canonical in zip(spellings, canonicals):
            aliases[clean(spelling)] = canonical
            aliases[canonical] = canonical
    return aliases


@pytest.fixture(scope="module")
def proto():
    path = ROOT / "scripts" / "rfc_prototype.py"
    spec = importlib.util.spec_from_file_location("rfc_prototype", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_has_the_four_required_sections():
    for heading in ["## 1. Two-stage architecture", "## 2. Canonical skill taxonomy",
                    "## 3. Explainable API JSON contract",
                    "## 4. Anti-leakage split, fairness and fallback"]:
        assert heading in RFC


def test_json_has_every_required_field():
    response = rfc_json()
    assert "model_version" in response
    for match in response["matches"]:
        for field in ["score", "matched_required", "missing_required",
                      "score_breakdown", "upskilling_tip"]:
            assert field in match


def test_json_scores_add_up_and_follow_the_cap_rule():
    for match in rfc_json()["matches"]:
        parts = match["score_breakdown"]
        assert 0 <= match["score"] <= 100
        assert abs(sum(parts.values()) - match["score"]) <= 0.5

        n_matched, n_missing = len(match["matched_required"]), len(match["missing_required"])
        assert abs(parts["required_skills"] - 55 * n_matched / (n_matched + n_missing)) <= 0.05

        if n_missing / (n_matched + n_missing) >= 0.5:
            assert match["cap_applied"] and match["score"] <= 40
        else:
            assert not match["cap_applied"] and parts["missing_skill_cap"] == 0
    assert any(m["cap_applied"] for m in rfc_json()["matches"])


def test_json_jobs_match_the_week1_data():
    jobs = {j["job_id"]: j for j in load("jobs")}
    for match in rfc_json()["matches"]:
        job = jobs[match["job_id"]]
        assert match["title"] == job["title"]
        required = {rfc_aliases()[clean(s)] for s in job["required_skills"]}
        preferred = {rfc_aliases()[clean(s)] for s in job["preferred_skills"]}
        assert set(match["matched_required"] + match["missing_required"]) == required
        assert set(match["matched_preferred"] + match["missing_preferred"]) == preferred


def test_docker_share_in_tip_matches_the_data():
    jobs = load("jobs")
    share = sum("Docker" in j["required_skills"] for j in jobs) / len(jobs)
    assert f"{share:.0%} of open jobs" in rfc_json()["matches"][0]["upskilling_tip"]
    assert f"{sum('Docker' in j['required_skills'] for j in jobs)} of the {len(jobs)}" in RFC


def test_split_counts_match_the_data():
    months = [o["applied_at"][5:7] for o in load("outcomes")]
    train = sum(m <= "04" for m in months)
    val, test = months.count("05"), months.count("06")
    assert (train, val, test) == (779, 246, 175)
    assert f"| {train} |" in RFC and f"| {val} |" in RFC and f"| {test} |" in RFC


def test_at_least_eight_alias_mappings():
    aliases = rfc_aliases()
    assert len({c for s, c in aliases.items() if s != c}) >= 8


def test_every_messy_spelling_in_the_data_is_mapped():
    aliases = rfc_aliases()
    for clean_name, spellings in SKILLS.items():
        expected = aliases[clean(clean_name)]
        for spelling in spellings:
            assert aliases.get(clean(spelling)) == expected, spelling


def test_alias_table_matches_the_prototype(proto):
    assert rfc_aliases() == proto.ALIASES


def test_fallback_weights_match_the_prototype(proto):
    w = proto.FALLBACK_WEIGHTS
    assert f"{w['required']} / {w['preferred']} / {w['experience']}" in RFC
    assert abs(sum(w.values()) - 100) < 0.05


def test_score_function_reproduces_the_json_example(proto):
    candidate = {"python", "sql", "git"}
    jobs = {j["job_id"]: j for j in load("jobs")}
    sims = {"J041": 0.43, "J038": 0.90}
    for match in rfc_json()["matches"]:
        raw = jobs[match["job_id"]]
        job = {"required": proto.normalize_skills(raw["required_skills"]),
               "preferred": proto.normalize_skills(raw["preferred_skills"]), "min_years": 0}
        score, parts, matched, missing, capped = proto.score_match(candidate, 3, job, sims[match["job_id"]])
        assert (score, parts, matched, missing, capped) == (
            match["score"], match["score_breakdown"], match["matched_required"],
            match["missing_required"], match["cap_applied"])


def test_cap_applied_means_the_rule_fired(proto):
    job = {"required": {"python", "docker", "sql"}, "preferred": {"git"}, "min_years": 0}
    score, parts, _, _, capped = proto.score_match(set(), 0, job, 0.0)
    assert capped and score <= 40 and parts["missing_skill_cap"] == 0.0  # already under 40


def test_job_without_preferred_skills_can_still_reach_100(proto):
    job = {"required": {"python", "sql"}, "preferred": set(), "min_years": 0}
    assert proto.score_match({"python", "sql"}, 1, job, 1.0)[0] == 100


@pytest.mark.parametrize("text", ["Developer from {city} with 2 years.",
                                  "Developer, based in {city}. 2 years.",
                                  "{city}-based developer with 2 years."])
def test_changing_city_does_not_change_the_result(proto, monkeypatch, text):
    jobs = [{"job_id": "J1", "title": "Backend Developer", "office": "Lahore",
             "required": {"python", "sql"}, "preferred": {"git"}, "min_years": 1}]
    matcher = proto.Matcher(jobs)
    base = {"candidate_id": "C1", "years_exp": 2, "raw_skills": ["Python", "git"],
            "resume_text": text.format(city="Lahore")}
    moved = dict(base, resume_text=text.format(city="Karachi"))
    result = matcher.match(base)
    assert json.loads(result)["matches"]  # the job was really scored
    assert result == matcher.match(moved)

    # Without the city filter the same swap does change the result, so the check works
    monkeypatch.setattr(proto, "strip_excluded_words", lambda t: t.lower())
    assert matcher.match(base) != matcher.match(moved)
