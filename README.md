# AI-Powered Resume & Candidate Screening System

This is a Machine Learning-based resume screening system built with Python, NLTK, Scikit-Learn, and Streamlit. It automates testing applicant resumes against a Job Description.

## Features Included
- **Resume Text Cleaning & Preprocessing:** Uses `NLTK` to strip out punctuation, standardize text, and remove stopwords.
- **Skill Extraction:** Employs regex boundaries to map predefined technology and soft skills present in unstructured text.
- **Job Description Parsing:** Processes the target job to establish a comparison baseline.
- **Resume-to-Role Similarity Scoring:** Uses `TF-IDF Vectorizer` and `Cosine Similarity` via `Scikit-Learn` to precisely measure how strongly a candidate's text aligns with the Job Description.
- **Candidate Ranking:** Shows scores dynamically sorted to identify top candidates instantly.
- **Skill Gap Identification:** Evaluates required skills found in the JD and highlights candidates missing them.

## Installation Methods

### Windows / Standard Setup
1. CD into this directory.
2. Create virtual environment: `python -m venv venv`
3. Activate environment: `.\venv\Scripts\activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Run the app: `streamlit run app.py`

## Using The System
1. We have provided sample datasets in the `/data` folder to help you demo the project.
2. In the UI, open the `sample_jd.txt` file and copy the text into the Job Description field.
3. In the Upload Resumes field, drag and drop the resumes located in `data/resumes/` directly in.
4. Click "Screen & Rank Candidates" to view the NLP in action.
