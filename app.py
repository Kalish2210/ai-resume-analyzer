"""
AI Resume Analyzer
------------------
Analyzes resume text against a job description using NLP keyword matching,
skill extraction, and scoring — without requiring an external API key.
Targets: Outmarket, Hylancer
"""

import re
import json
from collections import Counter
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# ── Skill taxonomy ──────────────────────────────────────────────
SKILL_CATEGORIES = {
    "Frontend": ["react", "reactjs", "javascript", "js", "typescript", "html", "css", "bootstrap",
                 "tailwind", "vue", "angular", "jquery", "webpack", "babel", "sass", "scss"],
    "Backend": ["python", "node", "nodejs", "express", "django", "flask", "fastapi", "java",
                "spring", "go", "golang", "ruby", "rails", "php"],
    "Database": ["sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "sqlite",
                 "nosql", "postgres", "snowflake", "bigquery"],
    "AI/ML": ["machine learning", "deep learning", "nlp", "llm", "openai", "langchain",
              "tensorflow", "pytorch", "scikit-learn", "sklearn", "pandas", "numpy",
              "transformers", "bert", "gpt", "ai", "ml", "neural network"],
    "Cloud/DevOps": ["aws", "gcp", "azure", "docker", "kubernetes", "ci/cd", "jenkins",
                     "github actions", "terraform", "linux", "bash"],
    "Data Engineering": ["etl", "pipeline", "airflow", "spark", "pyspark", "kafka",
                         "data pipeline", "data engineering", "dbt"],
}

def extract_text_tokens(text):
    """Lowercase and tokenize text."""
    return re.sub(r'[^\w\s]', ' ', text.lower()).split()

def extract_skills(text):
    """Extract skills from text using taxonomy matching."""
    text_lower = text.lower()
    found = {}
    for category, skills in SKILL_CATEGORIES.items():
        matched = [s for s in skills if re.search(r'\b' + re.escape(s) + r'\b', text_lower)]
        if matched:
            found[category] = matched
    return found

def keyword_score(resume_text, jd_text):
    """Score resume against JD based on keyword overlap."""
    jd_tokens = set(extract_text_tokens(jd_text))
    resume_tokens = set(extract_text_tokens(resume_text))

    # Filter meaningful words (length > 3)
    jd_keywords = {t for t in jd_tokens if len(t) > 3}
    matched = jd_keywords & resume_tokens
    missing = jd_keywords - resume_tokens

    score = round((len(matched) / len(jd_keywords)) * 100, 1) if jd_keywords else 0

    # Top missing keywords (most impactful)
    top_missing = sorted(missing, key=len, reverse=True)[:10]
    return score, list(matched)[:15], top_missing

def experience_score(resume_text):
    """Detect experience indicators in resume."""
    indicators = {
        "internships": len(re.findall(r'\b(intern|internship)\b', resume_text.lower())),
        "projects": len(re.findall(r'\b(project|built|developed|designed|implemented)\b', resume_text.lower())),
        "years": re.findall(r'(\d+)\s*(?:year|yr)', resume_text.lower()),
    }
    score = min(100, indicators["internships"] * 20 + indicators["projects"] * 10)
    return score, indicators

def generate_suggestions(resume_skills, jd_skills, missing_keywords):
    """Generate actionable improvement suggestions."""
    suggestions = []

    jd_cats = set(jd_skills.keys())
    resume_cats = set(resume_skills.keys())
    missing_cats = jd_cats - resume_cats

    for cat in missing_cats:
        skills_needed = jd_skills.get(cat, [])[:3]
        if skills_needed:
            suggestions.append(f"Add {cat} skills: {', '.join(skills_needed)}")

    if missing_keywords:
        suggestions.append(f"Include keywords: {', '.join(missing_keywords[:5])}")

    if not suggestions:
        suggestions.append("Strong match! Tailor your summary to mirror the JD language.")

    return suggestions

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    resume = data.get('resume', '')
    jd = data.get('jd', '')

    if not resume or not jd:
        return jsonify({'error': 'Both resume and job description are required'}), 400

    # Run analysis
    kw_score, matched_kw, missing_kw = keyword_score(resume, jd)
    exp_score, exp_indicators = experience_score(resume)
    resume_skills = extract_skills(resume)
    jd_skills = extract_skills(jd)

    # Skill overlap
    skill_overlap = {}
    for cat, skills in jd_skills.items():
        resume_cat_skills = resume_skills.get(cat, [])
        matched = [s for s in skills if s in resume_cat_skills]
        skill_overlap[cat] = {
            "jd_requires": skills,
            "you_have": resume_cat_skills,
            "matched": matched,
            "score": round(len(matched) / len(skills) * 100) if skills else 0
        }

    # Overall score
    overall = round(kw_score * 0.5 + exp_score * 0.3 +
                    (sum(v["score"] for v in skill_overlap.values()) /
                     max(len(skill_overlap), 1)) * 0.2, 1)

    suggestions = generate_suggestions(resume_skills, jd_skills, missing_kw)

    return jsonify({
        "overall_score": overall,
        "keyword_score": kw_score,
        "experience_score": exp_score,
        "matched_keywords": matched_kw,
        "missing_keywords": missing_kw[:8],
        "skill_overlap": skill_overlap,
        "resume_skills": resume_skills,
        "jd_skills": jd_skills,
        "suggestions": suggestions,
        "verdict": "Strong Match" if overall >= 70 else "Good Fit" if overall >= 50 else "Needs Work"
    })

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>AI Resume Analyzer</title>
  <style>
    *{margin:0;padding:0;box-sizing:border-box;}
    body{font-family:'Segoe UI',sans-serif;background:#0f172a;color:#e2e8f0;min-height:100vh;}
    header{background:#1e293b;padding:16px 32px;border-bottom:1px solid #334155;}
    header h1{color:#a78bfa;font-size:20px;}
    header p{color:#64748b;font-size:13px;margin-top:4px;}
    .container{max-width:1100px;margin:0 auto;padding:32px 24px;}
    .grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:24px;}
    label{font-size:13px;color:#94a3b8;font-weight:600;display:block;margin-bottom:8px;}
    textarea{width:100%;height:260px;background:#1e293b;border:1px solid #334155;border-radius:10px;
             padding:14px;color:#e2e8f0;font-size:13px;outline:none;resize:vertical;line-height:1.6;}
    textarea:focus{border-color:#a78bfa;}
    button{background:#a78bfa;color:#0f172a;border:none;border-radius:8px;padding:12px 32px;
           font-weight:700;font-size:15px;cursor:pointer;width:100%;margin-bottom:24px;}
    button:hover{opacity:0.88;}
    #results{display:none;}
    .score-row{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:24px;}
    .score-card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:20px;text-align:center;}
    .score-num{font-size:36px;font-weight:800;margin-bottom:4px;}
    .score-lbl{font-size:12px;color:#64748b;text-transform:uppercase;letter-spacing:1px;}
    .verdict{background:#1e293b;border:1px solid #a78bfa;border-radius:12px;padding:16px 20px;margin-bottom:20px;text-align:center;}
    .verdict .v-label{font-size:20px;font-weight:800;color:#a78bfa;}
    .card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:20px;margin-bottom:16px;}
    .card h3{font-size:14px;font-weight:700;margin-bottom:14px;color:#e2e8f0;}
    .tag{display:inline-block;font-size:11px;padding:3px 10px;border-radius:5px;margin:3px;}
    .tag.green{background:rgba(74,222,128,0.1);color:#4ade80;border:1px solid rgba(74,222,128,0.2);}
    .tag.red{background:rgba(248,113,113,0.1);color:#f87171;border:1px solid rgba(248,113,113,0.2);}
    .tag.blue{background:rgba(167,139,250,0.1);color:#a78bfa;border:1px solid rgba(167,139,250,0.2);}
    .skill-row{display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid #334155;}
    .skill-row:last-child{border-bottom:none;}
    .bar{height:6px;background:#334155;border-radius:3px;flex:1;margin:0 12px;}
    .bar-fill{height:100%;border-radius:3px;background:linear-gradient(90deg,#a78bfa,#38bdf8);}
    .sug{padding:10px 14px;background:rgba(167,139,250,0.08);border-left:3px solid #a78bfa;border-radius:0 6px 6px 0;margin-bottom:8px;font-size:13px;}
    .loading{text-align:center;padding:40px;color:#94a3b8;display:none;}
    @media(max-width:700px){.grid{grid-template-columns:1fr;}.score-row{grid-template-columns:1fr;}}
  </style>
</head>
<body>
<header>
  <h1>🤖 AI Resume Analyzer</h1>
  <p>Paste your resume and job description to get an instant match score and suggestions</p>
</header>
<div class="container">
  <div class="grid">
    <div><label>📄 Your Resume</label><textarea id="resume" placeholder="Paste your resume text here..."></textarea></div>
    <div><label>📋 Job Description</label><textarea id="jd" placeholder="Paste the job description here..."></textarea></div>
  </div>
  <button onclick="analyze()">🔍 Analyze Match</button>
  <div class="loading" id="loading">Analyzing your resume...</div>
  <div id="results">
    <div class="verdict"><div class="v-label" id="verdict"></div><div style="color:#64748b;font-size:13px;margin-top:4px;">Overall Assessment</div></div>
    <div class="score-row">
      <div class="score-card"><div class="score-num" id="overallScore" style="color:#a78bfa"></div><div class="score-lbl">Overall Match</div></div>
      <div class="score-card"><div class="score-num" id="kwScore" style="color:#38bdf8"></div><div class="score-lbl">Keyword Score</div></div>
      <div class="score-card"><div class="score-num" id="expScore" style="color:#4ade80"></div><div class="score-lbl">Experience Score</div></div>
    </div>
    <div class="grid">
      <div class="card"><h3>✅ Matched Keywords</h3><div id="matchedKw"></div></div>
      <div class="card"><h3>❌ Missing Keywords</h3><div id="missingKw"></div></div>
    </div>
    <div class="card"><h3>🛠️ Skill Coverage by Category</h3><div id="skillBreakdown"></div></div>
    <div class="card"><h3>💡 Suggestions to Improve</h3><div id="suggestions"></div></div>
  </div>
</div>
<script>
async function analyze() {
  const resume = document.getElementById('resume').value.trim();
  const jd = document.getElementById('jd').value.trim();
  if(!resume || !jd) return alert('Please paste both your resume and the job description.');
  document.getElementById('results').style.display = 'none';
  document.getElementById('loading').style.display = 'block';
  const res = await fetch('/analyze', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({resume, jd})
  });
  const data = await res.json();
  document.getElementById('loading').style.display = 'none';
  document.getElementById('results').style.display = 'block';
  document.getElementById('verdict').textContent = data.verdict;
  document.getElementById('overallScore').textContent = data.overall_score + '%';
  document.getElementById('kwScore').textContent = data.keyword_score + '%';
  document.getElementById('expScore').textContent = data.experience_score + '%';
  document.getElementById('matchedKw').innerHTML = data.matched_keywords.map(k => `<span class="tag green">${k}</span>`).join('');
  document.getElementById('missingKw').innerHTML = data.missing_keywords.map(k => `<span class="tag red">${k}</span>`).join('');
  document.getElementById('skillBreakdown').innerHTML = Object.entries(data.skill_overlap).map(([cat, info]) =>
    `<div class="skill-row"><span style="min-width:120px;font-size:13px">${cat}</span>
     <div class="bar"><div class="bar-fill" style="width:${info.score}%"></div></div>
     <span style="font-size:12px;color:#64748b;min-width:40px">${info.score}%</span></div>`
  ).join('') || '<p style="color:#64748b;font-size:13px">No skill categories detected in JD.</p>';
  document.getElementById('suggestions').innerHTML = data.suggestions.map(s => `<div class="sug">${s}</div>`).join('');
}
</script>
</body>
</html>
"""

if __name__ == '__main__':
    app.run(debug=True, port=5000)
