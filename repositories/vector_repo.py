import chromadb

client = chromadb.PersistentClient(path="./chroma_rag_db")
collection = client.get_or_create_collection(name="rag_docs")