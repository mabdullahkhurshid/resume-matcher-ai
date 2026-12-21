"""Tests for the skill taxonomy and extract_skills."""

import pytest

from matcher.taxonomy.normalizer import extract_skills, load_taxonomy


def skills_in(text):
    return extract_skills(text)["canonical_skills"]


def test_taxonomy_has_60_skills_and_80_aliases():
    taxonomy = load_taxonomy()
    assert len(taxonomy.skills) >= 60
    assert taxonomy.alias_count() >= 80


def test_resume_and_job_spellings_give_the_same_skills():
    resume = skills_in("NodeJS, Vue 3, C++, sklearn")
    job = skills_in("Node.js, Vue.js, C++, scikit-learn")
    assert resume == job == ["cpp", "nodejs", "scikit-learn", "vue"]


def test_cpp_and_csharp_match():
    assert skills_in("C++ and C# developer") == ["cpp", "csharp"]


def test_dotnet_and_nodejs_match():
    assert skills_in(".NET and Node.js services") == ["dotnet", "nodejs"]


def test_go_not_in_google_or_good():
    assert skills_in("Google Sheets & good leadership") == ["google-sheets"]


def test_r_not_in_react_or_rnd():
    assert "r" not in skills_in("React developer, led R&D projects")


def test_c_not_in_cpp_or_csharp():
    assert "c" not in skills_in("C++ and C#")


def test_ai_not_in_openai():
    assert "artificial-intelligence" not in skills_in("Used OpenAI APIs and email tools")


def test_short_tokens_match_when_they_are_skills():
    assert skills_in("Skills: Go, R, C, AI") == ["artificial-intelligence", "c", "go", "r"]


def test_duplicates_collapse_to_one_skill():
    result = extract_skills("Python, python3, PYTHON and Python")
    assert result == {"canonical_skills": ["python"], "matched_aliases": ["PYTHON", "Python", "python3"]}


def test_case_and_extra_spaces_are_ignored():
    assert skills_in("DOCKER, kubernetes\nnode   js") == ["docker", "kubernetes", "nodejs"]


def test_skill_at_end_of_sentence():
    assert skills_in("Most of my work is in Python.") == ["python"]


def test_messy_resume():
    resume = """
    SKILLS: python3 | Pandas/NumPy | sklearn, PyTorch; REST APIs (FastAPI)
    Dev-ops: DOCKER, k8s, AWS.  Soft skills: good communication, R&D reports.
    """
    assert skills_in(resume) == [
        "aws", "docker", "fastapi", "kubernetes", "numpy", "pandas",
        "python", "pytorch", "rest-api", "scikit-learn",
    ]


def test_empty_text_returns_empty_lists():
    assert extract_skills("") == {"canonical_skills": [], "matched_aliases": []}
    assert extract_skills("   \n") == {"canonical_skills": [], "matched_aliases": []}


def test_non_text_input_is_rejected():
    with pytest.raises(TypeError, match="text must be a str"):
        extract_skills(None)
