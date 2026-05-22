import os
from sentence_transformers import SentenceTransformer
import faiss
import pickle
DATA_PATH = "data"

def load_documents():
    documents = []
    for file in os.listdir(DATA_PATH):
        if file.endswith(".txt"):
            with open(os.path.join(DATA_PATH, file), "r", encoding="utf-8") as f:
                documents.append(f.read())
    return documents
def split_text(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])
    return chunks
def create_embeddings(chunks):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)
    return embeddings
def store_embeddings(embeddings, chunks):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    faiss.write_index(index, "vector_store.index")
def main():
    documents = load_documents()

    all_chunks = []
    for doc in documents:
        all_chunks.extend(split_text(doc))

    embeddings = create_embeddings(all_chunks)
    store_embeddings(embeddings, all_chunks)

    print("✅ Data ingestion completed successfully")

if __name__ == "__main__":
    main()
