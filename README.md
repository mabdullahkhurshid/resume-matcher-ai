# Resume Matcher AI

A Python project that matches candidates to jobs. Week 1 covers the project
setup and a synthetic dataset that is identical on every run.

It runs on a normal laptop CPU and needs no API keys.

## Setup (Windows PowerShell)

You need Git and Python 3.12 or newer.

**1. Clone the repo**

```powershell
git clone https://github.com/mabdullahkhurshid/resume-matcher-ai.git
cd resume-matcher-ai
```

**2. Install the requirements**

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass -Force
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`Set-ExecutionPolicy` lets PowerShell run the activate script in this window only.
On Mac or Linux, skip that line and activate with `source .venv/bin/activate`.

**3. Generate the data and run the tests**

```powershell
python src/matcher/data_gen.py
pytest
```

You should see these counts, then `24 passed` from pytest:

```
candidates: 300 rows
jobs: 60 rows
outcomes: 1200 rows
```

## Dataset

Files are saved in `data/synthetic/`. All data is fake.

| File | Rows | Contents |
|---|---|---|
| `candidates.jsonl` | 300 | City, experience, skills, resume text |
| `jobs.jsonl` | 60 | Title, required and preferred skills, date |
| `outcomes.jsonl` | 1,200 | Who applied, when, and whether they were shortlisted |

- **Reproducible:** seed 42 gives the same files every time. A test compares new
  output with the saved files, byte for byte.
- **Messy on purpose:** mixed casing, skill aliases such as `Node.js` and
  `NodeJS`, and fresh graduates with few or no skills.

## Design

- [RFC-001: Matching Assistant](docs/rfc-001-matching-assistant.md) describes how the matcher
  will work: two-stage ranking, skill taxonomy, API response, leakage and fairness rules.
- `python scripts/rfc_prototype.py` checks the RFC's latency and fairness claims
  (about 30 seconds).

## Project structure

- `src/matcher/data_gen.py`: creates the dataset
- `tests/`: checks the dataset and the RFC's examples
- `docs/`: design documents
- `scripts/`: the RFC prototype
- `.github/workflows/`: runs the tests on Linux and Windows for each Pull Request
- `taxonomy/`, `ranking/`, `safety/`, `api/` in `src/matcher/`: empty for now,
  used in later weeks
