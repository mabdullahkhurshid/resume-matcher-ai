# Resume Matcher AI

A Python project that matches candidates to jobs. Week 1 covers the project
setup and a synthetic dataset that is identical on every run. Week 2 adds a
skill taxonomy that turns messy skill names into canonical ones.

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

You should see these counts, then `39 passed` from pytest:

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

## Skill taxonomy

`data/taxonomy.json` maps 86 canonical skills to 150 aliases across ML, data,
backend, frontend and DevOps. `extract_skills` finds them in any text:

```python
from matcher.taxonomy import extract_skills

extract_skills("NodeJS, Vue 3, C++ and sklearn")
# {'canonical_skills': ['cpp', 'nodejs', 'scikit-learn', 'vue'],
#  'matched_aliases': ['C++', 'NodeJS', 'sklearn', 'Vue']}
```

- **Punctuation skills:** `C++`, `C#`, `.NET` and `Node.js` match as whole tokens.
  Python's `\b` fails on them, so the regex uses the lookarounds
  `(?<![A-Za-z0-9_+#.])` and `(?![A-Za-z0-9_+#.])`. A dot that ends a sentence
  still allows a match, so `I use Python.` finds Python.
- **No false positives on short names:** `Go`, `R`, `C`, `AI` and `ML` match only
  as written, so `Google`, `good`, `React`, `R&D`, `C-suite` and `OpenAI` are skipped.
- **Longest match wins:** `React Native` is `react-native`, not `react`.
- **Adding a skill** needs no code change: add it to the JSON. The Pydantic
  model rejects an alias used by two skills or written with stray capitals.

## Design

- [RFC-001: Matching Assistant](docs/rfc-001-matching-assistant.md) describes how the matcher
  will work: two-stage ranking, skill taxonomy, API response, leakage and fairness rules.
- `python scripts/rfc_prototype.py` checks the RFC's latency and fairness claims
  (about 30 seconds).

## Project structure

- `src/matcher/data_gen.py`: creates the dataset
- `src/matcher/taxonomy/normalizer.py`: finds skills in text
- `data/taxonomy.json`: canonical skills and their aliases
- `tests/`: checks the dataset, the RFC's examples and the skill extractor
- `docs/`: design documents
- `scripts/`: the RFC prototype
- `.github/workflows/`: runs the tests on Linux and Windows for each Pull Request
- `ranking/`, `safety/`, `api/` in `src/matcher/`: empty for now,
  used in later weeks
