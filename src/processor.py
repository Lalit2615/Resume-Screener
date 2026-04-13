import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
import docx2txt
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Quietly download necessary NLTK datasets at runtime if missing
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt_tab', quiet=True)
    nltk.download('punkt', quiet=True)

def extract_text_from_pdf(file):
    """Extract text from a provided PyPDF2 reader object / file."""
    try:
        reader = PdfReader(file)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
        return text
    except Exception as e:
        return ""

def extract_text_from_docx(file):
    """Extract text from a docx file."""
    try:
        text = docx2txt.process(file)
        return text
    except Exception as e:
        return ""

def extract_text(file):
    """Determine file type and route to appropriate extraction code."""
    file_name = file.name.lower()
    if file_name.endswith(".pdf"):
        return extract_text_from_pdf(file)
    elif file_name.endswith(".docx"):
        return extract_text_from_docx(file)
    elif file_name.endswith(".txt"):
        return file.getvalue().decode("utf-8")
    return ""

def clean_text(text):
    """
    NLP Preprocessing step:
    - remove URLs and special characters
    - convert to lowercase
    - tokenization & stop word removal using NLTK
    """
    # Remove URLs
    text = re.sub(r'http\S+', ' ', text)
    # Remove special characters substituting them with space
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = text.lower()
    
    # NLP Tokenization using NLTK
    try:
        tokens = word_tokenize(text)
        # NLTK Stop words
        stop_words = set(stopwords.words('english'))
        filtered_tokens = [w for w in tokens if w not in stop_words]
        return " ".join(filtered_tokens)
    except:
        # Fallback if punkt is failing for some system reason
        return text

def extract_skills(text, skills_list):
    """Extract identified skills using Regex targeting words/phrases."""
    text = text.lower()
    found_skills = set()
    for skill in skills_list:
        # Use regex to find exact word bounds to avoid partial overlapping words
        if re.search(r'\b' + re.escape(skill.lower()) + r'\b', text):
            found_skills.add(skill)
    return list(found_skills)

def calculate_similarity(resume_text, jd_text):
    """
    Calculate mathematical similarity between job description and resume.
    Uses TF-IDF Vectorization and Cosine Similarity.
    """
    # If text is empty, score is 0
    if not resume_text.strip() or not jd_text.strip():
        return 0.0
        
    vectorizer = TfidfVectorizer()
    # Fit transforming both texts into vectors
    vectors = vectorizer.fit_transform([jd_text, resume_text])
    
    # Calculate similarity score between the two vectors
    similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return similarity
