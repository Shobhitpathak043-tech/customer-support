
# rag_engine.py

import os
import hashlib

import chromadb

from pathlib import Path
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()


class RAGEngine:

    def __init__(self):

        self.pdf_folder = Path(
            os.getenv("PDF_FOLDER", "rag/pdfs")
        )

        self.db_folder = Path(
            os.getenv("CHROMA_FOLDER", "rag/chroma_db")
        )

        self.pdf_folder.mkdir(
            parents=True, exist_ok=True
        )

        self.db_folder.mkdir(
            parents=True, exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=str(self.db_folder)
        )

        self.collection_name = os.getenv(
            "COLLECTION_NAME", "customer_support_docs"
        )

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    # ---------------------------------
    # TEXT CHUNKING
    # ---------------------------------

    def split_text(self, text, chunk_size=180, overlap=30):

        words = text.split()

        chunks = []

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk = " ".join(words[start:end])

            if chunk.strip():
                chunks.append(chunk)

            if end >= len(words):
                break

            start = end - overlap

        return chunks

    # ---------------------------------
    # INDEX PDF DOCUMENTS
    # ---------------------------------

    def index_pdfs(self):

        print("\n[RAG] Starting PDF indexing...")

        documents = []
        ids = []
        metadatas = []

        pdf_files = list(self.pdf_folder.glob("*.pdf"))

        if not pdf_files:

            print("[RAG] No PDF documents found.")

            return 0

        for pdf_file in pdf_files:

            print("[RAG] Reading:", pdf_file.name)

            try:

                reader = PdfReader(str(pdf_file))

                for page_number, page in enumerate(
                    reader.pages, start=1
                ):

                    text = page.extract_text() or ""

                    if not text.strip():
                        continue

                    chunks = self.split_text(text)

                    for chunk_index, chunk in enumerate(chunks):

                        unique = (
                            f"{pdf_file.name}_"
                            f"{page_number}_"
                            f"{chunk_index}"
                        )

                        chunk_id = hashlib.sha256(
                            unique.encode("utf-8")
                        ).hexdigest()

                        documents.append(chunk)

                        ids.append(chunk_id)

                        metadatas.append({

                            "source": pdf_file.name,

                            "page": page_number,

                            "chunk": chunk_index

                        })

            except Exception as error:

                print(
                    f"[RAG] Error reading {pdf_file.name}: {error}"
                )

        if not documents:

            print("[RAG] No readable PDF text found.")

            return 0

        # Rebuild the collection to remove deleted documents
        self.client.delete_collection(
            name=self.collection_name
        )

        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        # Insert documents in batches
        batch_size = 100

        for start in range(0, len(documents), batch_size):

            end = start + batch_size

            self.collection.add(

                documents=documents[start:end],

                ids=ids[start:end],

                metadatas=metadatas[start:end]

            )

        print(
            f"[RAG] Successfully indexed {len(documents)} chunks."
        )

        return len(documents)

    # ---------------------------------
    # SEMANTIC SEARCH
    # ---------------------------------

    def search(self, query, top_k=4):

        if self.collection.count() == 0:

            return []

        result = self.collection.query(

            query_texts=[query],

            n_results=min(
                top_k,
                self.collection.count()
            ),

            include=[
                "documents",
                "metadatas",
                "distances"
            ]

        )

        output = []

        if not result["documents"]:

            return output

        documents = result["documents"][0]

        metadatas = result["metadatas"][0]

        distances = result["distances"][0]

        for document, metadata, distance in zip(
            documents, metadatas, distances
        ):

            # Lower cosine distance means greater similarity.
            if distance > 0.65:
                continue

            output.append({

                "text": document,

                "source": metadata["source"],

                "page": metadata["page"],

                "distance": round(float(distance), 4)

            })

        return output

    # ---------------------------------
    # DOCUMENT LIST
    # ---------------------------------

    def list_pdfs(self):

        return sorted(
            [file.name for file in self.pdf_folder.glob("*.pdf")]
        )

    # ---------------------------------
    # DATABASE COUNT
    # ---------------------------------

    def count_chunks(self):

        return self.collection.count()
