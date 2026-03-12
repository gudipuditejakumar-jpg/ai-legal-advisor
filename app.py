import faiss
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DB_PATH = "db"

def load_db():
    index = faiss.read_index(f"{DB_PATH}/index.faiss")

    with open(f"{DB_PATH}/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    with open(f"{DB_PATH}/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    return index, vectorizer, chunks

def ask_question(question, top_k=3):
    index, vectorizer, chunks = load_db()

    query_vec = vectorizer.transform([question]).toarray().astype(np.float32)
    distances, indices = index.search(query_vec, top_k)

    answers = [chunks[i] for i in indices[0]]
    return answers

if __name__ == "__main__":
    print("🧑‍⚖️ AI Legal Advisor (RAG)")
    print("Type 'exit' to quit\n")

    while True:
        query = input("Ask a legal question: ")
        if query.lower() == "exit":
            break

        results = ask_question(query)

        print("\n📚 Relevant Legal Information:\n")
        for i, res in enumerate(results, 1):
            print(f"{i}. {res[:500]}...\n")
