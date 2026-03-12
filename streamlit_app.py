import streamlit as st
import pickle
import faiss
import numpy as np
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq

# -------------------------
# Load environment variables
# -------------------------
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=api_key)

# -------------------------
# Load embedding model
# -------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# -------------------------
# Load FAISS database
# -------------------------
index = faiss.read_index("db/unified.index")

with open("db/texts.pkl", "rb") as f:
    texts = pickle.load(f)

with open("db/metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

# -------------------------
# Retrieve documents
# -------------------------
def retrieve_documents(query, top_k=5):

    query_embedding = embedding_model.encode([query])

    distances, indices = index.search(np.array(query_embedding), top_k)

    retrieved = []

    for idx in indices[0]:
        retrieved.append((texts[idx], metadata[idx]))

    return retrieved


# -------------------------
# Generate answer
# -------------------------
def generate_answer(query):

    retrieved = retrieve_documents(query)

    context = "\n".join([chunk for chunk, _ in retrieved])

    prompt = f"""
You are a helpful Indian legal assistant.

Use the legal context below to answer the user's question.

Explain the answer in simple language so a normal person can understand.

Answer format:

Legal Issue
Relevant Law
Explanation
What the person should do

LEGAL CONTEXT:
{context}

QUESTION:
{query}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are an expert legal advisor."},
            {"role": "user", "content": prompt}
        ],
    )

    answer = response.choices[0].message.content

    return answer, retrieved


# -------------------------
# Streamlit Page Config
# -------------------------
st.set_page_config(
    page_title="AI Legal Advisor",
    page_icon="⚖️",
    layout="wide"
)

# -------------------------
# Session State
# -------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "history" not in st.session_state:
    st.session_state.history = []

# -------------------------
# Sidebar
# -------------------------
with st.sidebar:

    st.title("⚖️ AI Legal Advisor")

    st.markdown("### 🕘 Search History")

    if st.session_state.history:

        for i, q in enumerate(reversed(st.session_state.history)):

            if st.button(q[:40], key=f"history_{i}"):

                st.session_state.messages.append(
                    {"role": "user", "content": q}
                )

    else:
        st.write("No previous searches")

    st.divider()

    if st.button("🧹 Clear Chat"):

        st.session_state.messages = []
        st.session_state.history = []
        st.rerun()

    st.divider()

    st.markdown("### ⚙️ How this AI works (RAG)")

    st.write("""
1️⃣ Your question is converted into **vector embeddings**

2️⃣ **FAISS vector database** searches legal documents

3️⃣ Top relevant legal sections are retrieved

4️⃣ **LLM generates the answer** based on those documents
""")

    st.divider()

    st.markdown("### 🧠 Technologies")

    st.write("""
• Streamlit  
• FAISS Vector Database  
• Sentence Transformers  
• Groq Llama-3 LLM  
""")

# -------------------------
# Main Title
# -------------------------
st.title("⚖️ AI Legal Advisor")

st.write(
"Ask legal questions based on **Indian law and real-life legal scenarios**."
)

# -------------------------
# Display Chat Messages
# -------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

# -------------------------
# Chat Input
# -------------------------
query = st.chat_input("Ask your legal question...")

if query:

    # store question
    st.session_state.history.append(query)

    st.session_state.messages.append(
        {"role": "user", "content": query}
    )

    with st.chat_message("user"):
        st.markdown(query)

    # generate answer
    with st.spinner("Searching legal database..."):

        answer, retrieved = generate_answer(query)

    with st.chat_message("assistant"):

        st.markdown(answer)

        # sources
        with st.expander("📚 Legal Sources Used"):

            if retrieved:

                for i, (chunk, meta) in enumerate(retrieved):

                    st.markdown(f"**Source {i+1}: {meta['source']}**")

                    st.write(chunk[:400])

                    st.divider()

            else:

                st.write("No sources retrieved")

        # rag explanation
        with st.expander("⚙️ How this answer was generated"):

            st.write("""
Step 1: Your question was converted into vector embeddings.

Step 2: FAISS searched the legal document database.

Step 3: The most relevant legal sections were retrieved.

Step 4: The LLM generated the answer based on those documents.
""")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )