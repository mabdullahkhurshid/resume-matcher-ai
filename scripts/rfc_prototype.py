"""Prototype of the matcher in docs/rfc-001-matching-assistant.md.

This is not the Week 3 matcher. It checks the RFC's claims:
1. Latency of both stages with 5,000 jobs and 50,000 candidates on a laptop CPU.
2. Embedding search over 5,000 jobs fits the Stage 1 budget.
3. Changing a candidate's city changes no score, and the check would catch it if it did.
4. The skills-only fallback returns valid, repeatable scores.
5. On the Week 1 validation month (May), shortlist rates rise with the score.
   June is the test month and is not looked at.

Run from the repo root:  python scripts/rfc_prototype.py   (about 30 seconds)
"""

import json
import random
import re
import statistics
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# ---- Skill taxonomy (the alias table in RFC section 2) ------------------------

ALIASES = {
    "python": "python", "python3": "python", "py": "python",
    "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs", "node": "nodejs",
    "javascript": "javascript", "js": "javascript", "java script": "javascript",
    "react": "react", "reactjs": "react", "react.js": "react",
    "vue": "vue", "vue3": "vue", "vue.js": "vue", "vuejs": "vue",
    "postgresql": "postgresql", "postgres": "postgresql", "psql": "postgresql",
    "scikit-learn": "scikit-learn", "sklearn": "scikit-learn", "scikit learn": "scikit-learn",
    "machine-learning": "machine-learning", "machine learning": "machine-learning",
    "ml": "machine-learning",
    "excel": "excel", "ms excel": "excel",
    "aws": "aws", "amazon web services": "aws",
    "c++": "cpp", "cpp": "cpp",
    "kubernetes": "kubernetes", "k8s": "kubernetes",
    "sql": "sql", "docker": "docker", "git": "git",
}


def normalize_skill(raw):
    """Trim, lowercase and collapse spaces, then look up the alias table."""
    key = " ".join(raw.strip().lower().split())
    return ALIASES.get(key)  # None means unknown: never matched, only logged


def normalize_skills(raw_skills):
    return {s for s in (normalize_skill(r) for r in raw_skills) if s}


# ---- Scoring rules (RFC section 1, Stage 2) ----------------------------------

WEIGHTS = {"required": 55, "preferred": 20, "experience": 15, "text": 10}
# No text model at all: the 10 text points are shared out in proportion
FALLBACK_WEIGHTS = {"required": 61.1, "preferred": 22.2, "experience": 16.7, "text": 0}
CAP = 40  # highest score when half or more of the required skills are missing

CITIES = {"karachi", "lahore", "islamabad", "rawalpindi", "faisalabad",
          "peshawar", "multan", "quetta", "hyderabad", "sialkot"}
TOKEN = re.compile(r"(?u)\b\w\w+\b")  # the same tokens TF-IDF uses


def strip_excluded_words(text):
    """Remove city names before text similarity, so location cannot affect scores."""
    return " ".join(t for t in TOKEN.findall(text.lower()) if t not in CITIES)


def score_match(cand_skills, years, job, text_sim, weights=WEIGHTS):
    """Return (score, breakdown, matched_required, missing_required, cap_applied)."""
    required, preferred = job["required"], job["preferred"]
    w_req, w_pref = weights["required"], weights["preferred"]
    if not preferred:  # move the points to required, so a perfect fit is still 100
        w_req, w_pref = w_req + w_pref, 0

    matched_req = sorted(required & cand_skills)
    missing_req = sorted(required - cand_skills)
    pref_cov = len(preferred & cand_skills) / len(preferred) if preferred else 0.0
    exp_fit = min(years / job["min_years"], 1.0) if job["min_years"] else 1.0

    parts = {
        "required_skills": w_req * len(matched_req) / len(required),
        "preferred_skills": w_pref * pref_cov,
        "experience": weights["experience"] * exp_fit,
        "text_similarity": weights["text"] * text_sim,
    }
    raw = sum(parts.values())
    cap_applied = len(missing_req) / len(required) >= 0.5  # the rule fired
    parts["missing_skill_cap"] = min(0.0, CAP - raw) if cap_applied else 0.0
    score = round(sum(parts.values()))
    breakdown = {k: round(v, 1) for k, v in parts.items()}
    return score, breakdown, matched_req, missing_req, cap_applied


# ---- Data at production scale -------------------------------------------------

ROLE_SKILLS = {
    "Backend Developer": ["python", "postgresql", "docker", "git", "sql", "aws", "nodejs", "kubernetes"],
    "Frontend Developer": ["javascript", "react", "vue", "git", "nodejs"],
    "Data Analyst": ["sql", "excel", "python", "postgresql", "machine-learning"],
    "ML Engineer": ["python", "machine-learning", "scikit-learn", "docker", "sql", "aws"],
    "Systems Engineer": ["cpp", "git", "docker", "kubernetes", "python"],
}
SPELLINGS = {}
for alias, canonical in ALIASES.items():
    SPELLINGS.setdefault(canonical, []).append(alias)


def messy(rng, canonical):
    s = rng.choice(SPELLINGS[canonical])
    return rng.choice([s, s.upper(), s.title(), s + " ", " " + s])


def make_jobs(rng, n):
    jobs = []
    for i in range(n):
        title = rng.choice(list(ROLE_SKILLS))
        skills = rng.sample(ROLE_SKILLS[title], len(ROLE_SKILLS[title]))
        jobs.append({
            "job_id": f"J{i:05d}", "title": title,
            "required": set(skills[:3]), "preferred": set(skills[3:5]),
            "min_years": rng.choice([0, 0, 1, 2, 3, 5]),
            "office": rng.choice(sorted(CITIES)).title(),
        })
    return jobs


def make_candidates(rng, n):
    cands = []
    for i in range(n):
        role = rng.choice(list(ROLE_SKILLS))
        years = 0 if rng.random() < 0.2 else rng.randint(1, 12)
        raw = [messy(rng, s) for s in rng.sample(ROLE_SKILLS[role], rng.randint(0, 5))]
        city = rng.choice(sorted(CITIES)).title()
        text = rng.choice([f"{role} from {city} with {years} years.",
                           f"{role}, based in {city}. {years} years.",
                           f"{city}-based {role} with {years} years."])
        cands.append({
            "candidate_id": f"C{i:05d}", "years_exp": years, "raw_skills": raw, "city": city,
            "resume_text": f"{text} Skills: {', '.join(raw)}",
        })
    return cands


def job_text(job):
    office = f" office in {job['office']}" if job.get("office") else ""
    return f"{job['title']}{office} " + " ".join(sorted(job["required"] | job["preferred"]))


# ---- The two stages -----------------------------------------------------------

class Matcher:
    def __init__(self, jobs, text_model=True):
        self.jobs = jobs
        req, pref = {}, {}
        for i, job in enumerate(jobs):
            for s in job["required"]:
                req.setdefault(s, []).append(i)
            for s in job["preferred"]:
                pref.setdefault(s, []).append(i)
        self.req_index = {s: np.array(v) for s, v in req.items()}
        self.pref_index = {s: np.array(v) for s, v in pref.items()}
        self.demand = {s: len(v) / len(jobs) for s, v in req.items()}  # over open jobs
        self.text_model = None
        if text_model:
            # Vocabulary comes from job posts only: candidate words not in any job add nothing
            self.text_model = TfidfVectorizer().fit([job_text(j) for j in jobs])
            self.job_matrix = self.text_model.transform([job_text(j) for j in jobs])
        self.weights = WEIGHTS if self.text_model else FALLBACK_WEIGHTS
        self.model_version = "rules-v1+tfidf" if self.text_model else "rules-v1+skills"

    def stage1(self, cand, k=100):
        skills = normalize_skills(cand["raw_skills"])
        points = np.zeros(len(self.jobs))
        for s in skills:
            if s in self.req_index:
                points[self.req_index[s]] += 2
            if s in self.pref_index:
                points[self.pref_index[s]] += 1
        sims = np.zeros(len(self.jobs))
        if self.text_model:
            q = self.text_model.transform([strip_excluded_words(cand["resume_text"])])
            sims = (self.job_matrix @ q.T).toarray().ravel()
        recall = points + 3 * sims
        order = np.lexsort((np.arange(len(self.jobs)), -recall))  # ties: lower job index first
        return skills, order[:k], sims

    def stage2(self, cand, skills, top, sims, top_k=10):
        results = []
        for i in top:
            job = self.jobs[i]
            score, breakdown, matched, missing, capped = score_match(
                skills, cand["years_exp"], job, float(sims[i]), self.weights)
            results.append((score, job["job_id"], job, breakdown, matched, missing, capped))
        results.sort(key=lambda r: (-r[0], r[1]))  # ties broken by job_id
        matches = []
        for score, job_id, job, breakdown, matched, missing, capped in results[:top_k]:
            if missing:
                tip_skill = max(missing, key=lambda s: (self.demand.get(s, 0), s))
                tip = (f"Learn {tip_skill}: it is required for this job and in "
                       f"{self.demand.get(tip_skill, 0):.0%} of open jobs.")
            else:
                tip = "You have every required skill for this job."
            matches.append({
                "job_id": job_id, "title": job["title"], "score": score,
                "score_breakdown": breakdown,
                "matched_required": matched, "missing_required": missing,
                "matched_preferred": sorted(job["preferred"] & skills),
                "missing_preferred": sorted(job["preferred"] - skills),
                "cap_applied": capped, "upskilling_tip": tip,
            })
        return json.dumps({"candidate_id": cand["candidate_id"], "model_version": self.model_version,
                           "fallback_used": self.text_model is None, "matches": matches})

    def match(self, cand):
        return self.stage2(cand, *self.stage1(cand))


# ---- Checks -------------------------------------------------------------------

def p(values, pct):
    return statistics.quantiles(values, n=100)[pct - 1]


def check_latency(rng):
    jobs, cands = make_jobs(rng, 5_000), make_candidates(rng, 50_000)
    t = time.perf_counter()
    matcher = Matcher(jobs)
    print(f"Index for 5,000 jobs built in {time.perf_counter() - t:.2f} s")

    s1, s2, total = [], [], []
    for cand in rng.sample(cands, 2_000):
        t0 = time.perf_counter()
        out = matcher.stage1(cand)
        t1 = time.perf_counter()
        matcher.stage2(cand, *out)
        t2 = time.perf_counter()
        s1.append((t1 - t0) * 1000)
        s2.append((t2 - t1) * 1000)
        total.append((t2 - t0) * 1000)
    print("Latency over 2,000 requests (ms):     p50    p95    p99")
    for name, v in [("Stage 1 recall", s1), ("Stage 2 re-rank", s2), ("Both stages", total)]:
        print(f"  {name:<20}{p(v, 50):>14.2f}{p(v, 95):>7.2f}{p(v, 99):>7.2f}")
    return matcher, cands


def check_embedding_search():
    """Cost of Stage 1 vector search: 5,000 stored job vectors of 384 numbers (MiniLM size)."""
    np_rng = np.random.default_rng(42)
    jobs = np_rng.standard_normal((5_000, 384)).astype(np.float32)
    jobs /= np.linalg.norm(jobs, axis=1, keepdims=True)
    times = []
    for _ in range(2_000):
        q = np_rng.standard_normal(384).astype(np.float32)
        t = time.perf_counter()
        sims = jobs @ (q / np.linalg.norm(q))
        np.argpartition(-sims, 99)[:100]
        times.append((time.perf_counter() - t) * 1000)
    print(f"Embedding search, 5,000 x 384: p95 {p(times, 95):.2f} ms")


def count_city_changes(matcher, cands, rng, n=500):
    changed = 0
    for cand in rng.sample(cands, n):
        new_city = rng.choice([c.title() for c in sorted(CITIES) if c.title() != cand["city"]])
        moved = dict(cand, city=new_city, resume_text=cand["resume_text"].replace(cand["city"], new_city))
        changed += matcher.match(cand) != matcher.match(moved)
    return changed


def check_city_has_no_effect(matcher, cands):
    global strip_excluded_words
    with_filter = count_city_changes(matcher, cands, random.Random(7))
    real_filter = strip_excluded_words
    strip_excluded_words = lambda text: text.lower()  # turn the city filter off
    without_filter = count_city_changes(matcher, cands, random.Random(7))
    strip_excluded_words = real_filter
    print(f"City swap on 500 candidates: {with_filter} results changed "
          f"({without_filter} changed with the city filter turned off)")
    assert with_filter == 0 and without_filter > 0


def check_fallback(jobs, cands):
    fallback = Matcher(jobs, text_model=False)
    first = [fallback.match(c) for c in cands[:200]]
    again = [fallback.match(c) for c in cands[:200]]
    scores = [m["score"] for r in first for m in json.loads(r)["matches"]]
    assert first == again and all(0 <= s <= 100 for s in scores)
    assert all(json.loads(r)["fallback_used"] for r in first)
    print(f"Skills-only fallback: 200 candidates, same output twice, scores {min(scores)}-{max(scores)}")


def load_week1(name):
    path = Path("data/synthetic") / f"{name}.jsonl"
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def check_week1_bands():
    """Score bands on May (validation). Fitted only on jobs posted before May; June unused."""
    cands = {c["candidate_id"]: c for c in load_week1("candidates")}
    jobs = {j["job_id"]: {"job_id": j["job_id"], "title": j["title"], "created_at": j["created_at"],
                          "required": normalize_skills(j["required_skills"]),
                          "preferred": normalize_skills(j["preferred_skills"]), "min_years": 0}
            for j in load_week1("jobs")}
    model = TfidfVectorizer().fit([job_text(j) for j in jobs.values() if j["created_at"] < "2025-05"])

    bands = {"0-40": [], "41-60": [], "61-80": [], "81-100": []}
    for o in load_week1("outcomes"):
        if not o["applied_at"].startswith("2025-05"):
            continue
        c, j = cands[o["candidate_id"]], jobs[o["job_id"]]
        q = model.transform([strip_excluded_words(c["resume_text"])])
        sim = float((model.transform([job_text(j)]) @ q.T).toarray()[0, 0])
        score = score_match(normalize_skills(c["raw_skills"]), c["years_exp"], j, sim)[0]
        band = "0-40" if score <= 40 else "41-60" if score <= 60 else "61-80" if score <= 80 else "81-100"
        bands[band].append(o["shortlisted"])

    print("Week 1 data, May applications (score band: applications, shortlist rate)")
    rates = []
    for band, labels in bands.items():
        rates.append(sum(labels) / len(labels))
        print(f"  {band:>7}: {len(labels):>4}  {rates[-1]:.0%}")
    assert rates == sorted(rates), "shortlist rate must rise with the score"


if __name__ == "__main__":
    rng = random.Random(42)
    matcher, cands = check_latency(rng)
    check_embedding_search()
    check_city_has_no_effect(matcher, cands)
    check_fallback(matcher.jobs, cands)
    check_week1_bands()
