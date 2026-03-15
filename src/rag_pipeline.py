import os
import io
import json
from typing import List, Dict, Any
import openai
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter,
    FieldCondition, MatchValue
)
import PyPDF2
import uuid

try:
    from langfuse import Langfuse
    from langfuse.decorators import observe, langfuse_context
    LANGFUSE_ENABLED = bool(os.getenv("LANGFUSE_SECRET_KEY"))
except ImportError:
    LANGFUSE_ENABLED = False

COLLECTION_NAME = "finance_docs"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536

SYSTEM_PROMPT = """Jesteś ekspertem ds. analizy finansowej. Twoim zadaniem jest odpowiadanie na pytania 
dotyczące dokumentów finansowych na podstawie dostarczonego kontekstu.

ZASADY:
1. Odpowiadaj TYLKO na podstawie dostarczonego kontekstu — nie wymyślaj danych
2. Jeśli w kontekście nie ma odpowiedzi, powiedz to wprost
3. Podawaj konkretne liczby i daty gdy są dostępne
4. Pisz po polsku, jasno i profesjonalnie
5. Przy analizach finansowych zaznaczaj jednostki (PLN, EUR, %, itd.)

KONTEKST Z DOKUMENTÓW:
{context}
"""


class RAGPipeline:
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        # Use in-memory Qdrant for Streamlit Cloud (no persistence needed for demo)
        self.qdrant = QdrantClient(":memory:")
        self._ensure_collection()

        if LANGFUSE_ENABLED:
            self.langfuse = Langfuse(
                public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
                secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
                host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
            )

    def _ensure_collection(self):
        try:
            self.qdrant.get_collection(COLLECTION_NAME)
        except Exception:
            self.qdrant.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)
            )

    def _extract_text_from_pdf(self, file_bytes: bytes, filename: str) -> List[Dict]:
        """Extract text from PDF and split into chunks."""
        chunks = []
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if not text or len(text.strip()) < 50:
                    continue
                # Split page into chunks of ~500 chars with 100 char overlap
                page_chunks = self._split_text(text, chunk_size=500, overlap=100)
                for chunk in page_chunks:
                    chunks.append({
                        "text": chunk,
                        "file": filename,
                        "page": page_num + 1
                    })
        except Exception as e:
            print(f"Error extracting PDF {filename}: {e}")
        return chunks

    def _split_text(self, text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
        """Simple character-based chunking with overlap."""
        text = " ".join(text.split())  # normalize whitespace
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk.strip())
            start += chunk_size - overlap
        return chunks

    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings from OpenAI."""
        response = self.openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts
        )
        return [item.embedding for item in response.data]

    def load_documents(self, uploaded_files) -> Dict:
        """Process and index uploaded PDF files."""
        all_chunks = []
        file_count = 0

        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.read()
            chunks = self._extract_text_from_pdf(file_bytes, uploaded_file.name)
            all_chunks.extend(chunks)
            if chunks:
                file_count += 1

        if not all_chunks:
            return {"success": False, "error": "Nie udało się wyodrębnić tekstu z plików PDF"}

        try:
            # Get embeddings in batches of 50
            batch_size = 50
            points = []
            for i in range(0, len(all_chunks), batch_size):
                batch = all_chunks[i:i + batch_size]
                texts = [c["text"] for c in batch]
                embeddings = self._get_embeddings(texts)
                for chunk, embedding in zip(batch, embeddings):
                    points.append(PointStruct(
                        id=str(uuid.uuid4()),
                        vector=embedding,
                        payload=chunk
                    ))

            self.qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
            return {"success": True, "chunks": len(all_chunks), "files": file_count}

        except Exception as e:
            return {"success": False, "error": str(e)}

    def _search_context(self, query: str, top_k: int = 3) -> List[Dict]:
        """Search for relevant document chunks."""
        query_embedding = self._get_embeddings([query])[0]
        results = self.qdrant.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_embedding,
            limit=top_k,
            with_payload=True
        )
        return [
            {
                "text": r.payload["text"],
                "file": r.payload["file"],
                "page": r.payload.get("page", "?"),
                "score": r.score,
                "snippet": r.payload["text"][:120] + "..."
            }
            for r in results
        ]

    def query(self, question: str, chat_history: List[Dict], model: str = "gpt-4o-mini", top_k: int = 3) -> Dict:
        """Run RAG query with chat history."""
        trace = None
        if LANGFUSE_ENABLED:
            trace = self.langfuse.trace(name="rag_query", input={"question": question, "model": model})

        # Retrieve context
        sources = self._search_context(question, top_k=top_k)
        context = "\n\n---\n\n".join([
            f"[{s['file']}, strona {s['page']}]\n{s['text']}"
            for s in sources
        ])

        # Build messages with chat history (last 6 turns for context window)
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
        for msg in chat_history[-6:]:
            if msg["role"] in ("user", "assistant"):
                messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": question})

        try:
            response = self.openai_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=1000
            )
            answer = response.choices[0].message.content
            usage = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens
            }

            if trace:
                trace.update(output={"answer": answer}, metadata=usage)

            return {"answer": answer, "sources": sources, "usage": usage}

        except Exception as e:
            return {
                "answer": f"❌ Błąd podczas generowania odpowiedzi: {str(e)}",
                "sources": [],
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
