# 🧠 System Logic & Explanation

This document provides a clear, technically sound explanation of how our Original AI Resume Screener works. You can use this to easily explain the project to recruiters, HR managers, or an evaluation panel.

## 1. Project Structure & Originality
Unlike bulk copy-pasted templates, this project uses a modular and scalable structure. 
- **`app.py`**: Acts as the dynamic front-end built natively for data-science workflows.
- **`src/processor.py`**: The independent Machine Learning backend. It completely insulates the mathematical logic from the user interface.

## 2. The NLP Workflow (How we read resumes)
Before a machine can score a candidate, unstructured data like PDFs and Word Docs must become clean, comparable numbers.
1. **Extraction**: We use `PyPDF2` and `docx2txt` to scrape raw text from uploaded files.
2. **Noise Reduction (NLTK)**: Resumes contain a lot of "noise"—words like "the", "and", "is", and random special characters. Our system uses the Natural Language Toolkit (`NLTK`) to detect and remove these "Stop Words".
3. **Punctuation & Normalization**: All text is converted to lowercase and scrubbed of links and symbols. This ensures that "Python," and "python" are mathematically treated as the exact same skill.

## 3. How Resumes are Scored (The Math)
We calculate the final "Match Score" using a classic Natural Language Processing approach: **TF-IDF Vectorization** and **Cosine Similarity**.

* **TF-IDF (Term Frequency-Inverse Document Frequency):** The system evaluates both the Job Description and the Resume. It gives a higher mathematical weight to keywords that appear frequently in your specific text but rarely in general language (e.g., "TensorFlow" gets a high weight, whereas "work" gets a low weight).
* **Cosine Similarity:** Instead of just checking if words match, the algorithm imagines the Job Description as an arrow (vector) pointing in space, and the Resume as another arrow in space. It measures the cosine of the angle between these two arrows. 
    * If the arrows are pointing in the exact same direction (Angle = 0), the match score is 100%. 
    * If they are completely unrelated (Angle = 90), the score is 0%.

## 4. Why Certain Candidates Rank Higher
A candidate achieves a higher Match Score when they prominently feature the exact **highly-weighted terms** found in the Job Description, minus the fluff. 

For example, our generated `alice_smith_resume.txt` scores high against the Data Science job description because her text aggressively uses specifically targeted terms ("Python", "Deep Learning", "TensorFlow", "Pandas", "AWS") with minimal unrelated fluff, causing their TF-IDF vectors to align tightly. 

`bob_jones_resume.txt` ranks very low because, while he is a qualified software engineer, terms like "Java," "Spring Boot," and "HTML" are entirely absent from the target Job Description, warping his vector away from the goal.

## 5. Identifying Skill Gaps (What Skills Are Missing)
Similarity scoring alone is a black box. To provide transparency to HR teams, the system pairs the ML approach with a deterministic **Regex Mapping Engine**.
1. We maintain a `DEFAULT_SKILLS` database arrays containing common industry keywords.
2. The code independently scans the Job Description and the Resume for these words.
3. By running a Set Difference operation (`Missing Skills = Job_Skills - Resume_Skills`), we output the exact technical gaps, allowing hiring managers to make human-in-the-loop decisions on whether a candidate is worth interviewing despite missing a minor skill.
