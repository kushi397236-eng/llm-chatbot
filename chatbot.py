import pickle
import faiss
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Load FAISS index
index = faiss.read_index("vector_store.index")

# Load text chunks
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

# Load embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Load FREE Hugging Face LLM
qa_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)

def retrieve_chunks(query, top_k=3):
    query_embedding = embed_model.encode([query])
    distances, indices = index.search(query_embedding, top_k)
    return [chunks[i] for i in indices[0]]

def generate_answer(context, question):
    prompt = f"""
Answer the question using ONLY the context below.
If the answer is not in the context, say "Not available in the provided data."

Context:
{context}

Question:
{question}
"""
    response = qa_pipeline(prompt, max_length=200)
    return response[0]["generated_text"]

def chat():
    print("🤖 College Chatbot (type 'exit' to quit)\n")

    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break

        relevant_chunks = retrieve_chunks(query)
        context = "\n".join(relevant_chunks)

        answer = generate_answer(context, query)
        print("\nBot:", answer, "\n")

if __name__ == "__main__":
    chat()

