"""Generate fake job-matching data. The same seed always gives the same data."""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

START = datetime(2025, 1, 1)  # fixed date, never datetime.now()

CITIES = ["Karachi", "Lahore", "Islamabad", "Faisalabad", "Peshawar", "Multan"]

# Clean name -> messy ways people write it
SKILLS = {
    "Python": ["Python", "python ", "PYTHON"],
    "Node.js": ["Node.js", "NodeJS", "node js"],
    "JavaScript": ["JavaScript", "javascript", "JS"],
    "React": ["React", "ReactJS", "react.js"],
    "SQL": ["SQL", "sql", "Sql "],
    "Docker": ["Docker", "docker", "DOCKER "],
    "Git": ["Git", "git", "GIT "],
    "Excel": ["Excel", "MS Excel", "excel "],
    "Machine Learning": ["Machine Learning", "ML", "machine learning"],
}

# Messy name -> clean name
ALIASES = {alias: name for name, aliases in SKILLS.items() for alias in aliases}

ROLES = {
    "Backend Developer": ["Python", "SQL", "Docker", "Git", "Node.js"],
    "Frontend Developer": ["JavaScript", "React", "Git", "Node.js"],
    "Data Analyst": ["SQL", "Excel", "Python", "Git"],
    "ML Engineer": ["Python", "Machine Learning", "SQL", "Docker"],
}


def make_candidates(rng):
    candidates = []
    for i in range(1, 301):
        city = rng.choice(CITIES)
        role = rng.choice(list(ROLES))

        if rng.random() < 0.2:  # about 20% are fresh graduates
            years = 0
            skills = rng.sample(ROLES[role], rng.randint(0, 2))
            text = "Fresh graduate looking for a first job."
        else:
            years = rng.randint(1, 12)
            skills = rng.sample(ROLES[role], rng.randint(2, 4))
            text = f"{role} from {city} with {years} years of experience."

        raw_skills = [rng.choice(SKILLS[s]) for s in skills]
        if raw_skills:
            text += " Skills: " + ", ".join(raw_skills)

        candidates.append({
            "candidate_id": f"C{i:04d}",
            "city": city,
            "years_exp": years,
            "raw_skills": raw_skills,
            "resume_text": text,
        })
    return candidates


def make_jobs(rng):
    jobs = []
    for i in range(1, 61):
        title = rng.choice(list(ROLES))
        skills = rng.sample(ROLES[title], len(ROLES[title]))  # shuffled copy
        created = START + timedelta(days=rng.randint(0, 149), minutes=rng.randint(0, 1439))
        jobs.append({
            "job_id": f"J{i:03d}",
            "title": title,
            "required_skills": skills[:3],
            "preferred_skills": skills[3:],
            "created_at": created.isoformat(),
        })
    return jobs


def make_outcomes(rng, candidates, jobs):
    # Choosing from all pairs means nobody applies to the same job twice
    pairs = [(c, j) for c in candidates for j in jobs]
    outcomes = []
    for candidate, job in rng.sample(pairs, 1200):
        # People apply 1 to 30 days after the job is posted
        created = datetime.fromisoformat(job["created_at"])
        applied = created + timedelta(days=rng.randint(1, 29), minutes=rng.randint(0, 1439))

        # More matching skills and experience give a better chance
        has = [ALIASES[s] for s in candidate["raw_skills"]]
        matches = sum(skill in has for skill in job["required_skills"])
        chance = 0.1 + 0.2 * matches + 0.02 * candidate["years_exp"]

        outcomes.append({
            "candidate_id": candidate["candidate_id"],
            "job_id": job["job_id"],
            "applied_at": applied.isoformat(),
            "shortlisted": int(rng.random() < chance),
        })
    return outcomes


def generate_dataset(seed=42):
    rng = random.Random(seed)
    candidates = make_candidates(rng)
    jobs = make_jobs(rng)
    outcomes = make_outcomes(rng, candidates, jobs)
    return {"candidates": candidates, "jobs": jobs, "outcomes": outcomes}


def write_dataset(data, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        # newline="\n" gives the same bytes on Windows, Mac and Linux
        with open(folder / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    dataset = generate_dataset(seed=42)
    write_dataset(dataset, "data/synthetic")
    for name, rows in dataset.items():
        print(f"{name}: {len(rows)} rows")
