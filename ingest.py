import os
import pickle
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_PATH = "data"
DB_PATH = "db"

model = SentenceTransformer("all-MiniLM-L6-v2")

texts = []
metadata = []


def load_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()

    return text


def load_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_text(text, chunk_size=500):
    chunks = []
    start = 0

    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size

    return chunks


for root, dirs, files in os.walk(DATA_PATH):

    for file in files:

        file_path = os.path.join(root, file)

        if file.endswith(".pdf"):
            print("Reading PDF:", file_path)
            document_text = load_pdf(file_path)

        elif file.endswith(".txt"):
            print("Reading TXT:", file_path)
            document_text = load_txt(file_path)

        else:
            continue

        chunks = chunk_text(document_text)

        for chunk in chunks:
            texts.append(chunk)
            metadata.append({"source": file_path})


print("Total chunks:", len(texts))

embeddings = model.encode(texts)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

os.makedirs(DB_PATH, exist_ok=True)

faiss.write_index(index, os.path.join(DB_PATH, "unified.index"))

with open(os.path.join(DB_PATH, "texts.pkl"), "wb") as f:
    pickle.dump(texts, f)

with open(os.path.join(DB_PATH, "metadata.pkl"), "wb") as f:
    pickle.dump(metadata, f)

print("Vector database created successfully")