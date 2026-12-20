# Resume Matcher AI

A Python project that matches candidates to jobs. Week 1 covers the project
setup and a synthetic dataset that is identical on every run.

It runs on a normal laptop CPU and needs no API keys.

## Setup (Windows PowerShell)

**1. Clone the repo**

```powershell
git clone https://github.com/mabdullahkhurshid/resume-matcher-ai.git
cd resume-matcher-ai
```

**2. Install the requirements**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Mac or Linux, activate with `source .venv/bin/activate`.

**3. Generate the data and run the tests**

```powershell
python src/matcher/data_gen.py
pytest
```

## Dataset

Files are saved in `data/synthetic/`. All data is fake.

| File | Rows | Contents |
|---|---|---|
| `candidates.jsonl` | 300 | City, experience, skills, resume text |
| `jobs.jsonl` | 60 | Title, required and preferred skills, date |
| `outcomes.jsonl` | 1,200 | Who applied, when, and whether they were shortlisted |

- **Reproducible:** seed 42 gives the same files every time.
- **Messy on purpose:** mixed casing, skill aliases such as `Node.js` and
  `NodeJS`, and fresh graduates with few or no skills.

## Project structure

- `src/matcher/data_gen.py`: creates the dataset
- `tests/`: checks the dataset
- `taxonomy/`, `ranking/`, `safety/`, `api/` in `src/matcher/`: empty for now,
  used in later weeks
