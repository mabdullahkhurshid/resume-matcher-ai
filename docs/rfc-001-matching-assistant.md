# RFC-001: Smart Resume-to-Job Matching Assistant

**Status:** Draft · **Author:** mabdullahkhurshid · **Date:** 2026-12-21

**Problem.** A bare "64% match" is not trusted. For each job, the matcher returns a 0-100 score
**with its reasons**: matched and missing required skills, and the points each part added.
**Scale:** 50,000 candidates, 5,000 active jobs. **Target:** p95 under 150 ms on CPU, no paid
APIs, no LLM in scoring.

## 1. Two-stage architecture

```
Candidate -> Normalize skills -> Stage 1: Recall      -> Stage 2: Re-rank + explain -> JSON
                                 5,000 -> 100 jobs       100 -> top 10 jobs
                                 p95 budget 25 ms        p95 budget 100 ms
```

**Latency budget (p95):** 25 ms (Stage 1) + 100 ms (Stage 2) + 25 ms (API work) = **150 ms**.
The prototype measured about 7 ms and 4 ms, which is about 100 requests per second per core.

**Stage 1: recall (cheap, wide, must not miss good jobs).**
- **Skill inverted index:** each skill points to the jobs that list it (`docker -> [J002, J013, ...]`).
  A candidate's skill adds 2 points to jobs that require it and 1 point to jobs that prefer it.
- **Vector search:** cosine similarity of `all-MiniLM-L6-v2` embeddings (free, CPU). These are
  computed when a profile or job is saved, so a request only compares against 5,000 stored
  vectors (p95 about 1 ms). This finds jobs for fresh graduates who list few skills.
- **Selection:** keep the top 100 by skill points + 3 × similarity. Target recall@100 of at
  least 95%, measured once real job volumes exist.

**Stage 2: re-rank (precise, explained).** For each of the 100 jobs:

```
score = 55 x required_coverage    share of required skills the candidate has
      + 20 x preferred_coverage   share of preferred skills
      + 15 x experience_fit       min(years / job minimum, 1); 1 if no minimum
      + 10 x text_similarity      0-1, reused from Stage 1
```

- **Weights:** required skills dominate, so nothing else can make up for them. Text gets only 10
  points, so polished wording cannot carry a score. A job with no preferred skills moves those
  20 points to required skills, so a perfect fit is 100 for every job.
- **Missing-skill cap:** missing **half or more of the required skills** caps the score at
  **40**. The cut is shown as `missing_skill_cap`, so the parts still add up.
- **Deterministic:** results are sorted by score, with ties broken by `job_id`.
- **Calibration:** a higher score must mean a better chance of being shortlisted. On the Week 1
  May data, shortlist rates were 28% for scores 0-40, 61% for 41-60, 70% for 61-80 and 91% for
  81-100 (169 / 31 / 23 / 23 applications). June is kept for the final test. Week 3 fits the
  weights by logistic regression on January-April, and keeps them only if the May bands still rise.

## 2. Canonical skill taxonomy

**Normalization:** trim, lowercase, collapse spaces, then an exact alias lookup. There is no
fuzzy matching, so `Java` never matches `JavaScript`. Unknown spellings are not matched, and
they are logged for review. The table is a versioned file, and its version is in every response.

| Messy spellings | Canonical skill |
|---|---|
| `Python`, `python3`, `py` | `python` |
| `Node.js`, `NodeJS`, `node js`, `node` | `nodejs` |
| `JavaScript`, `JS`, `java script` | `javascript` |
| `React`, `ReactJS`, `react.js` | `react` |
| `Vue`, `Vue3`, `Vue.js`, `VueJS` | `vue` |
| `PostgreSQL`, `Postgres`, `psql` | `postgresql` |
| `scikit-learn`, `sklearn`, `scikit learn` | `scikit-learn` |
| `Machine Learning`, `ML` | `machine-learning` |
| `Excel`, `MS Excel` | `excel` |
| `AWS`, `Amazon Web Services` | `aws` |
| `C++`, `cpp` | `cpp` |
| `Kubernetes`, `k8s` | `kubernetes` |
| `SQL`, `Docker`, `Git` | `sql`, `docker`, `git` |

**Mandatory vs nice-to-have:**
- **Two lists:** the job form has `required_skills` (1-8) and `preferred_skills`.
- **Free-text posts:** "Must have" or "Requirements" become required. "Nice to have", "Plus" or
  "Bonus" become preferred. Anything unclear becomes required, and the recruiter confirms it.
- **Required skills** are worth 55 points and trigger the cap. **Preferred skills** are worth 20,
  with no cap.

## 3. Explainable API JSON contract

`GET /v1/candidates/{candidate_id}/matches?top_k=10` (FastAPI; `top_k` 1-50; `404` if unknown).
The example candidate has Python, SQL and Git, with 3 years of experience. J041 and J038 are
real Week 1 jobs; the similarity values are examples.

```json
{
  "candidate_id": "C_DEMO",
  "model_version": "rules-v1+emb",
  "taxonomy_version": "2026.12.1",
  "fallback_used": false,
  "matches": [
    {
      "job_id": "J041",
      "title": "Backend Developer",
      "score": 66,
      "score_breakdown": {"required_skills": 36.7, "preferred_skills": 10.0, "experience": 15.0,
                          "text_similarity": 4.3, "missing_skill_cap": 0.0},
      "matched_required": ["python", "sql"],
      "missing_required": ["docker"],
      "matched_preferred": ["git"],
      "missing_preferred": ["nodejs"],
      "cap_applied": false,
      "upskilling_tip": "Learn docker: it is required for this job and in 40% of open jobs."
    },
    {
      "job_id": "J038",
      "title": "ML Engineer",
      "score": 40,
      "score_breakdown": {"required_skills": 18.3, "preferred_skills": 20.0, "experience": 15.0,
                          "text_similarity": 9.0, "missing_skill_cap": -22.3},
      "matched_required": ["python"],
      "missing_required": ["docker", "machine-learning"],
      "matched_preferred": ["sql"],
      "missing_preferred": [],
      "cap_applied": true,
      "upskilling_tip": "Learn docker: it is required for this job and in 40% of open jobs."
    }
  ]
}
```

- **`score_breakdown`:** points per part, adding up to `score` (give or take rounding). J038
  would score 62, but it is missing 2 of its 3 required skills, so it is capped at 40.
- **`upskilling_tip`:** a template filled with the missing required skill that most open jobs
  ask for. Docker is required in 24 of the 60 Week 1 jobs. No LLM writes it, so it cannot make
  things up.
- **`model_version` and `fallback_used`:** show which scoring path produced the result (see 4.3).

## 4. Anti-leakage split, fairness and fallback

### 4.1 Chronological split

| Part | Months (2025) | Week 1 applications | Used for |
|---|---|---|---|
| Train | January-April | 779 | Fitting weights and the text vocabulary |
| Validation | May | 246 | Choosing weights, checking score bands |
| Test | June | 175 | One final check |

- **Why not random:** in production the model always predicts the future from the past. A random
  split mixes June applications into training, so the model learns from the future and offline
  results look better than real use.
- **No look-ahead:** everything is fitted on training months only. No feature may use anything
  created after the application, such as interview invites or the label itself. Applications
  from the 14 days before a cut-off are left out, because their outcome may not be known yet.
- **Repeat candidates:** 125 of the 134 June candidates also applied before May, so results are
  also reported for new candidates only.

### 4.2 Fairness: excluded proxy features

Only an allow-list reaches the score: skills, years of experience and cleaned resume text.

| Excluded from scoring | Why |
|---|---|
| Gender, name, photo, religion, marital status | Protected attributes or close proxies |
| Age, date of birth, graduation year | Age discrimination. Graduation year gives age away |
| City and address | City stereotypes. Location is an opt-in filter, never a score |
| University name | Proxy for family wealth, not skill |
| CNIC and phone number | Identity data with no link to skill |

- **Text cleaning:** city names are removed from resume text, using the text model's own tokens,
  so "Lahore." and "Lahore-based" are caught too. Week 4 adds names, universities and years.
- **Experience:** this can stand in for age, so it only counts against the job's own minimum
  and is capped. Extra years add nothing.
- **Tests:** swapping a candidate's city must change no result. In Week 4, each city's share of
  applications scoring 60 or more must be at least 0.8 of the best city's share (the four-fifths
  rule), checked for cities with at least 30 applications.

### 4.3 Deterministic fallback

| Failure | What happens | `model_version` |
|---|---|---|
| Embedding model fails to load | Text similarity comes from TF-IDF, built from job posts at start-up | `rules-v1+tfidf` |
| TF-IDF also fails | Skill index only. The 10 text points are shared out: 61.1 / 22.2 / 16.7 | `rules-v1+skills` |
| Learned weights missing or corrupt | Use the hand-set weights stored in code | `rules-v1` |
| Taxonomy fails to load | The service refuses to start, and the previous version keeps serving | none |

Any fallback sets `fallback_used: true`. Every path is pure rules, so the same input gives the
same output.

## 5. Verification

- **Prototype:** `scripts/rfc_prototype.py` uses 5,000 jobs and 50,000 candidates on a laptop
  CPU. It checks the latency figures above. The city swap changed 0 of 500 results (499 of 500
  with cleaning turned off). The fallback gave the same output twice.
- **Tests:** 24 `pytest` tests check that:
  - the JSON parts add up and follow the cap rule;
  - J041 and J038 match the data;
  - every messy spelling is in the alias table;
  - the split counts are right.
