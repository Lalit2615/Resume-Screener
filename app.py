import streamlit as st
import pandas as pd
from src.processor import extract_text, clean_text, extract_skills, calculate_similarity

# Predefined comprehensive list of IT/Tech skills
DEFAULT_SKILLS = [
    "Python", "Java", "C++", "C#", "Ruby", "PHP", "JavaScript", "TypeScript", "HTML", "CSS",
    "SQL", "NoSQL", "MongoDB", "PostgreSQL", "MySQL", "Redis", "Cassandra",
    "Machine Learning", "Data Science", "Artificial Intelligence", "Deep Learning", "NLP",
    "Natural Language Processing", "Computer Vision", "TensorFlow", "PyTorch", "Keras",
    "Scikit-Learn", "Pandas", "NumPy", "Matplotlib", "Seaborn",
    "AWS", "Azure", "GCP", "Google Cloud", "Docker", "Kubernetes", "Terraform", "Ansible",
    "Git", "GitHub", "GitLab", "CI/CD", "Jenkins", "Agile", "Scrum",
    "React", "Angular", "Vue.js", "Node.js", "Express.js", "Django", "Flask", "FastAPI",
    "Spring Boot", "REST API", "GraphQL", "Microservices", "System Design",
    "Linux", "Unix", "Bash", "Shell Scripting", "Cybersecurity", "Excel", "Power BI", "Tableau"
]

st.set_page_config(page_title="AI Resume Screener", page_icon="📄", layout="wide")

st.title("📄 AI-Powered Resume & Candidate Screening System")
st.markdown("""
Welcome to the AI Resume Screener! 
This system uses **Natural Language Processing (NLP)** to automatically analyze candidate resumes, compare them against the Job Description, extract matching skills, and rank candidates based on their overall fit.
""")

st.divider()

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📝 1. Job Description")
    st.markdown("Paste the requirements or description for the role.")
    jd_input = st.text_area("Job Description", height=250, label_visibility="collapsed")

with col2:
    st.subheader("📂 2. Upload Candidate Resumes")
    st.markdown("Upload resumes in PDF, TXT, or DOCX formats.")
    uploaded_files = st.file_uploader("Upload Resumes", type=["pdf", "txt", "docx"], accept_multiple_files=True, label_visibility="collapsed")

st.divider()

col_btn, _, _ = st.columns([1, 1, 1])

if col_btn.button("🚀 Screen & Rank Candidates", type="primary", use_container_width=True):
    if not jd_input.strip():
        st.warning("⚠️ Please provide a Job Description.")
    elif not uploaded_files:
        st.warning("⚠️ Please upload at least one candidate resume.")
    else:
        with st.spinner("Processing resumes using NLP and extracting skills..."):
            
            # Process Job Description
            clean_jd = clean_text(jd_input)
            jd_skills = extract_skills(jd_input, DEFAULT_SKILLS)
            
            results = []
            
            for file in uploaded_files:
                # Read specific resume
                raw_text = extract_text(file)
                clean_resume = clean_text(raw_text)
                
                # NLP Similarity Score using TF-IDF and Cosine Similarity
                similarity_score = calculate_similarity(clean_resume, clean_jd) * 100
                
                # Extract Skills
                resume_skills = extract_skills(raw_text, DEFAULT_SKILLS)
                
                # Skill Gap Calculation
                missing_skills = list(set(jd_skills) - set(resume_skills))
                matched_skills = list(set(jd_skills).intersection(set(resume_skills)))
                
                results.append({
                    "Candidate Name / File": file.name,
                    "Match Score (%)": round(similarity_score, 2),
                    "Matched Skills": ", ".join(matched_skills) if matched_skills else "None",
                    "Missing Skills": ", ".join(missing_skills) if missing_skills else "None",
                    "All Extracted Skills": ", ".join(resume_skills) if resume_skills else "None"
                })
            
            df_results = pd.DataFrame(results)
            # Rank candidates
            df_results = df_results.sort_values(by="Match Score (%)", ascending=False).reset_index(drop=True)
            df_results.index += 1  # Start ranking from 1
            
            st.success("✅ Screening Complete! See the candidate rankings below.")
            
            st.subheader("🏆 Candidate Rankings")
            
            # Format dataframe view
            st.dataframe(
                df_results[['Candidate Name / File', 'Match Score (%)', 'Matched Skills', 'Missing Skills']].style.background_gradient(subset=["Match Score (%)"], cmap="Greens", vmin=0, vmax=100),
                use_container_width=True
            )
            
            st.subheader("🔍 Detailed NLP Analysis & Skill Gaps")
            for idx, row in df_results.iterrows():
                with st.expander(f"#{idx} - {row['Candidate Name / File']} (Score: {row['Match Score (%)']}%)"):
                    st.write(f"**✅ Matched Job Skills:** {row['Matched Skills']}")
                    st.write(f"**❌ Missing Job Skills:** {row['Missing Skills']}")
                    st.write(f"**🛠️ Extracted Resume Skills:** {row['All Extracted Skills']}")

st.markdown("---")
st.caption("Powered by Natural Language Processing (NLTK) & Machine Learning (Scikit-Learn)")
