"""
improvement_resources.py
------------------------
Curated local catalog of free, openly accessible YouTube videos/playlists and
PDF guides mapped to placement improvement areas.

Design & Integrity Rules:
- Contains ONLY verified, free, publicly accessible links (no subscriptions,
  paywalls, or logins required).
- Never scrapes websites or generates dynamic/guessed URLs at runtime.
- Resources are matched strictly to the improvement areas actually surfaced
  for the student, and never claim to guarantee placement.
"""

from __future__ import annotations

from typing import Any, Dict, List

from model_training import normalize_col_name


# All URLs below were verified live against YouTube oEmbed or direct PDF HTTP 200 checks.
CURATED_RESOURCES: Dict[str, List[Dict[str, str]]] = {
    "coding_aptitude": [
        {
            "title": "Quantitative Aptitude Tutorials (Placement Prep Playlist)",
            "format": "YouTube",
            "description": "Free chapter-wise YouTube playlist by CareerRide covering quantitative aptitude topics commonly tested in campus placement assessments.",
            "url": "https://www.youtube.com/playlist?list=PLpyc33gOcbVA4qXMoQ5vmhefTruk5t9lt",
        },
        {
            "title": "Data Structures - Full Course Using C and C++",
            "format": "YouTube",
            "description": "Beginner-friendly freeCodeCamp course walking through arrays, linked lists, stacks, queues, trees, and graphs.",
            "url": "https://www.youtube.com/watch?v=B31LgI4Y4DQ",
        },
        {
            "title": "MIT 6.006 Introduction to Algorithms — Recitation Notes",
            "format": "PDF",
            "description": "Freely accessible MIT OpenCourseWare PDF introducing algorithmic thinking, asymptotic complexity, and core data structures.",
            "url": "https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/c6d8f06c6f11e3342633dec85498f551_MIT6_006S20_r01.pdf",
        },
    ],
    "projects": [
        {
            "title": "Git and GitHub for Beginners - Crash Course",
            "format": "YouTube",
            "description": "freeCodeCamp walkthrough on version control, branching, and publishing clean project repositories on GitHub.",
            "url": "https://www.youtube.com/watch?v=RGOj5yH7evk",
        },
        {
            "title": "Build 15 JavaScript Projects - Vanilla JavaScript Course",
            "format": "YouTube",
            "description": "Step-by-step freeCodeCamp project tutorial for building practical portfolio applications from scratch.",
            "url": "https://www.youtube.com/watch?v=3PHXvlpOkf4",
        },
        {
            "title": "GitHub Education: Git Cheat Sheet",
            "format": "PDF",
            "description": "Free two-page printable PDF summarizing everyday Git setup, branching, and collaboration commands.",
            "url": "https://education.github.com/git-cheat-sheet-education.pdf",
        },
    ],
    "internships": [
        {
            "title": "Stanford Career Education: Resume & Cover Letter Examples",
            "format": "PDF",
            "description": "Open university PDF guide with student resume formatting examples and internship-ready bullet structures.",
            "url": "https://careered.stanford.edu/sites/g/files/sbiybj22801/files/media/file/resume-and-cover-letter-examples.pdf",
        },
        {
            "title": "Stanford Career Education: CAR Method for Resume Content",
            "format": "PDF",
            "description": "Free PDF worksheet explaining the Context-Action-Result framework for describing projects and internship work.",
            "url": "https://careered.stanford.edu/sites/g/files/sbiybj22801/files/media/file/car-method-for-developing-resume-content.docx-1.pdf",
        },
        {
            "title": "Git Tutorial for Beginners: Learn Git in 1 Hour",
            "format": "YouTube",
            "description": "Concise beginner tutorial covering team Git workflows frequently used in software internships.",
            "url": "https://www.youtube.com/watch?v=8JJ101D3knE",
        },
    ],
    "communication": [
        {
            "title": "Master Behavioral Interviews (for Software Engineers)",
            "format": "YouTube",
            "description": "freeCodeCamp guide to structuring STAR interview responses, technical storytelling, and clear communication.",
            "url": "https://www.youtube.com/watch?v=8hpSMnCwCxY",
        },
        {
            "title": "Communication Skills for Interviews",
            "format": "YouTube",
            "description": "Practical video covering clarity, pacing, active listening, and answering HR and technical prompts smoothly.",
            "url": "https://www.youtube.com/watch?v=yJNUfbWjGB4",
        },
        {
            "title": "Harvard Law School: Interviewing Guide for Candidates",
            "format": "PDF",
            "description": "Freely accessible PDF guide covering candidate preparation, clarity, and virtual or in-person interview best practices.",
            "url": "https://hls.harvard.edu/wp-content/uploads/2022/08/Video-interviewing-for-candidates.pdf",
        },
    ],
    "academics": [
        {
            "title": "Harvard CS50 – Full Computer Science University Course",
            "format": "YouTube",
            "description": "Full open university course on freeCodeCamp strengthening core CS foundations, C, Python, SQL, and problem solving.",
            "url": "https://www.youtube.com/watch?v=8mAITcNt710",
        },
        {
            "title": "SQL Tutorial - Full Database Course for Beginners",
            "format": "YouTube",
            "description": "Comprehensive freeCodeCamp course reinforcing DBMS concepts and SQL queries for coursework and technical rounds.",
            "url": "https://www.youtube.com/watch?v=HXV3zeQKqGY",
        },
        {
            "title": "Python for Everybody (PY4E) Textbook",
            "format": "PDF",
            "description": "Free open-access textbook PDF by Dr. Charles Severance covering programming fundamentals step by step.",
            "url": "https://do1.dr-chuck.com/pythonlearn/EN_us/pythonlearn.pdf",
        },
    ],
    "backlogs": [
        {
            "title": "Learn Python - Full Course for Beginners",
            "format": "YouTube",
            "description": "Accessible freeCodeCamp programming course to build core coding confidence while clearing pending subjects.",
            "url": "https://www.youtube.com/watch?v=rfscVS0vtbw",
        },
        {
            "title": "Python for Everybody (PY4E) Textbook",
            "format": "PDF",
            "description": "Free open-access PDF notes and exercises useful for structured semester exam and lab review.",
            "url": "https://do1.dr-chuck.com/pythonlearn/EN_us/pythonlearn.pdf",
        },
    ],
    "certifications": [
        {
            "title": "Learn Python - Full Course for Beginners",
            "format": "YouTube",
            "description": "Free 4-hour beginner course on freeCodeCamp to build foundational skills before pursuing verified certifications.",
            "url": "https://www.youtube.com/watch?v=rfscVS0vtbw",
        },
        {
            "title": "SQL Tutorial - Full Database Course for Beginners",
            "format": "YouTube",
            "description": "Free database and SQL foundations course supporting backend, data, and software engineering learning tracks.",
            "url": "https://www.youtube.com/watch?v=HXV3zeQKqGY",
        },
    ],
}


def map_feature_to_resource_category(col_name: str) -> str | None:
    """
    Map an improvement-area column name to a curated free resource category.
    Returns None if no specific curated category matches the column.
    """
    norm = normalize_col_name(col_name)
    if "backlog" in norm:
        return "backlogs"
    if any(tok in norm for tok in ("coding", "aptitude", "etest", "programming", "iq")):
        return "coding_aptitude"
    if "project" in norm:
        return "projects"
    if "intern" in norm or "training" in norm:
        return "internships"
    if any(tok in norm for tok in ("soft", "comm", "rating")):
        return "communication"
    if "cert" in norm or "workshop" in norm:
        return "certifications"
    if any(tok in norm for tok in ("cgpa", "gpa", "degree", "prev_sem", "academic", "tenth", "10th", "ssc", "twelfth", "12th", "hsc")):
        return "academics"
    return None


def get_resources_for_improvement_areas(
    improvement_areas: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Return 2-3 verified free YouTube/PDF resources for each improvement area
    currently shown for the student.
    """
    grouped: List[Dict[str, Any]] = []
    for area in improvement_areas:
        col = str(area.get("feature", ""))
        label = str(area.get("label", col.replace("_", " ")))
        category = map_feature_to_resource_category(col)
        if not category or category not in CURATED_RESOURCES:
            continue
        resources = CURATED_RESOURCES[category][:3]
        if resources:
            grouped.append(
                {
                    "feature": col,
                    "label": label,
                    "resources": resources,
                }
            )
    return grouped
