import os
import glob
import json
import requests
import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings

# Ollama Embedding Function memakai 'nomic-embed-text'
class OllamaEmbeddingFunction(EmbeddingFunction):
    def __init__(self, model_name="nomic-embed-text", url="http://localhost:11434/api/embeddings"):
        self.model_name = model_name
        self.url = url
        self.session = requests.Session()  # Reuse koneksi HTTP agar lebih cepat

    def __call__(self, input: Documents) -> Embeddings:
        embeddings = []
        for text in input:
            try:
                response = self.session.post(
                    self.url,
                    json={"model": self.model_name, "prompt": text}
                )
                if response.status_code == 200:
                    embeddings.append(response.json()["embedding"])
                else:
                    embeddings.append([0.0] * 768)
            except Exception:
                embeddings.append([0.0] * 768)
        return embeddings

DB_PATH = "./chroma_db"
STATE_FILE = os.path.join(DB_PATH, "indexed_files.json")

# Inisialisasi Database Vektor
chroma_client = chromadb.PersistentClient(path=DB_PATH)
embedding_fn = OllamaEmbeddingFunction()

collection = chroma_client.get_or_create_collection(
    name="liana_memory",
    embedding_function=embedding_fn
)

def load_index_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_index_state(state: dict):
    os.makedirs(DB_PATH, exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

def build_knowledge_base():
    """Hanya mengindeks file .txt yang baru ditambahkan, diubah, atau dihapus di folder 'knowledge/'."""
    global collection
    knowledge_dir = "knowledge"
    if not os.path.exists(knowledge_dir):
        os.makedirs(knowledge_dir)
        print(f"Folder '{knowledge_dir}' otomatis dibuat. Silakan isi file .txt di dalamnya.")
        return

    # Reset koleksi lama satu kali saat migrasi pertama agar tidak terjadi duplikasi ID lama
    if not os.path.exists(STATE_FILE) and collection.count() > 0:
        chroma_client.delete_collection("liana_memory")
        collection = chroma_client.get_or_create_collection(
            name="liana_memory",
            embedding_function=embedding_fn
        )

    indexed_state = load_index_state()
    txt_files = glob.glob(os.path.join(knowledge_dir, "**", "*.txt"), recursive=True)

    # Petakan path relatif -> (path lengkap, waktu modifikasi terakhir)
    current_files = {}
    for file_path in txt_files:
        rel_path = os.path.relpath(file_path, knowledge_dir).replace("\\", "/")
        current_files[rel_path] = (file_path, os.path.getmtime(file_path))

    # 1. Hapus memori dari file yang sudah dihapus dari folder knowledge/
    deleted_files = [rel for rel in indexed_state if rel not in current_files]
    for rel_path in deleted_files:
        collection.delete(where={"source_path": rel_path})
        del indexed_state[rel_path]
        print(f"[RAG] Menghapus data file yang dihapus: {rel_path}")

    # 2. Cari file yang baru ditambahkan atau isinya baru diubah
    files_to_update = [
        (rel_path, full_path, mtime)
        for rel_path, (full_path, mtime) in current_files.items()
        if rel_path not in indexed_state or indexed_state[rel_path] != mtime
    ]

    if not files_to_update and not deleted_files:
        print(f"RAG siap digunakan ({collection.count()} fakta tersimpan, tidak ada file baru).")
        return

    total_new_facts = 0
    for rel_path, full_path, mtime in files_to_update:
        # Bersihkan baris lama milik file ini jika file merupakan hasil edit
        if rel_path in indexed_state:
            collection.delete(where={"source_path": rel_path})

        file_name = os.path.basename(full_path)
        with open(full_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]

        if lines:
            documents = []
            metadatas = []
            ids = []
            for idx, line in enumerate(lines):
                documents.append(line)
                metadatas.append({"source": file_name, "source_path": rel_path})
                ids.append(f"{rel_path}::line_{idx}")

            collection.upsert(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            total_new_facts += len(documents)

        indexed_state[rel_path] = mtime

    save_index_state(indexed_state)
    print(f"Berhasil memperbarui {total_new_facts} fakta dari {len(files_to_update)} file baru/berubah ke RAG!")

def query_knowledge(user_query: str, n_results: int = 2) -> str:
    """Mencari fakta yang paling relevan berdasarkan pertanyaan user."""
    if collection.count() == 0:
        return ""

    results = collection.query(
        query_texts=[user_query],
        n_results=min(n_results, collection.count())
    )

    retrieved_docs = results.get("documents", [[]])[0]
    if retrieved_docs:
        context_str = "\n".join([f"- {doc}" for doc in retrieved_docs])
        return f"\nRelevant Background Memories:\n{context_str}\n"
    return ""