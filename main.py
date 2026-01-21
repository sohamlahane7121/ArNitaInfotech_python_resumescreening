import os
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
import nltk

# Download NLTK stopwords if not already done
nltk.download('stopwords')


# Function to extract text from PDF
def extract_text_from_pdf(pdf_path):
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        text = ''
        for page in reader.pages:
            text += page.extract_text()
        return text


# Function to preprocess text (lowercase, remove stopwords)
def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    words = text.lower().split()
    filtered_words = [word for word in words if word not in stop_words]
    return ' '.join(filtered_words)


# Function to get all PDF files from the hardcoded directory
def get_resumes_from_directory(directory_path):
    if not os.path.exists(directory_path):
        print(f"Directory '{directory_path}' does not exist.")
        return []
    resume_paths = [os.path.join(directory_path, f) for f in os.listdir(directory_path) if f.endswith('.pdf')]
    if not resume_paths:
        print(f"No PDF files found in '{directory_path}'.")
    return resume_paths


# Main function
def main():
    # Hardcoded resume directory path
    directory_path = r"C:\Users\hp\Desktop\resumes"

    # Get job description from user
    job_description = input("Enter the job description: ")
    processed_job_desc = preprocess_text(job_description)

    # Get resume files from the directory
    resume_paths = get_resumes_from_directory(directory_path)
    if not resume_paths:
        return

    # Extract and preprocess resume texts
    resumes = []
    for path in resume_paths:
        text = extract_text_from_pdf(path)
        # Optional debug: Uncomment the next line to print extracted text
        # print(f"Extracted text from {os.path.basename(path)}: {text[:200]}...")  # First 200 chars
        processed_text = preprocess_text(text)
        resumes.append((os.path.basename(path), processed_text))

    # Combine job desc and resumes for vectorization
    documents = [processed_job_desc] + [resume[1] for resume in resumes]

    # Vectorize using TF-IDF
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)

    # Compute cosine similarity between job desc and each resume
    job_vector = tfidf_matrix[0]
    threshold = 0.2  # Lowered threshold for better matching; adjust as needed (e.g., 0.1)
    results = []
    for i, resume in enumerate(resumes):
        resume_vector = tfidf_matrix[i + 1]
        similarity = cosine_similarity(job_vector, resume_vector)[0][0]
        status = "Compatible" if similarity > threshold else "Not Compatible"
        results.append((resume[0], status, similarity))  # Include score for debugging

    # Display results
    print("\nResume Screening Results:")
    for filename, status, score in results:
        print(f"{filename}: {status} (Score: {score * 100:.0f}%)")


if __name__ == "__main__":
    main()