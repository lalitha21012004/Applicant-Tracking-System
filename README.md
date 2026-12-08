AI-Powered Applicant Tracking System (ATS)

A centralized hiring and resume-screening dashboard built with Python, Scikit-learn, pypdf, Matplotlib, and Streamlit.

Features

Centralized Candidate Dashboard: Track, search, and filter applicants by lifecycle stage (Applied, Interview, Selected, Rejected), minimum AI match score, or skill keywords, and export filtered shortlists as CSV.

Lazy Resume Document Mining (yield Generators): Streams and parses uploaded .pdf and .txt resumes on demand via stream_uploaded_resumes without loading all raw files into memory at once.

Custom Python Decorators (@wraps):

@timed_step: Measures and logs execution latency (in milliseconds) for AI similarity scoring in the dashboard KPI row.

@validate_stage: Enforces valid lifecycle transitions across Applied, Interview, Selected, and Rejected.

AI Resume-to-JD Similarity & Recommendations: Vectorizes the target job description and candidate resumes using n-gram TF-IDF (TfidfVectorizer) and cosine_similarity, outputting match percentages, matched/missing skills, and hiring recommendations (Strong Fit, Consider, Low Fit).

Automated Deadline Tracking & Pipeline Analytics: Uses the iter_deadline_alerts generator to flag overdue or upcoming review deadlines, paired with Matplotlib charts for stage distribution and candidate match rankings.

Tech Stack

Language & Patterns: Python 3.10+ (lazy yield generators, @functools.wraps decorators, datetime)

AI & Document Mining: Scikit-learn (TfidfVectorizer, cosine_similarity) and pypdf

Frontend & Visualization: Streamlit, Matplotlib, Pandas, and NumPy

Installation & Usage

Install dependencies:

pip install streamlit scikit-learn pandas numpy matplotlib pypdf


Run the Streamlit application:

streamlit run ats_system.py


Use the dashboard:

Paste or customize the Target Job Description and upload .pdf/.txt resumes in the sidebar.

Review ranked candidates and skill gaps in Candidate Rankings, update lifecycle stages in Add / Update Lifecycle, monitor due dates in Deadline Alerts, and inspect charts in Pipeline Analytics.

Project Structure

.
├── ats_system.py                                   # Main Streamlit + AI ATS application
├── AI_Applicant_Tracking_System_Documentation.pdf  # Single-page technical documentation
└── README.md                                       # Project setup and usage guide
