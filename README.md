# 📊 FinanceRAG — Inteligentny asystent dokumentów finansowych

> RAG Pipeline do analizy raportów biznesowych z historią rozmów i monitoringiem kosztów.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?logo=streamlit)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-green?logo=openai)
![Qdrant](https://img.shields.io/badge/Qdrant-VectorDB-purple)
![Langfuse](https://img.shields.io/badge/Langfuse-Monitoring-orange)

---

## 🧠 Czym jest RAG?

**RAG (Retrieval-Augmented Generation)** to architektura AI, która łączy:
- **wyszukiwanie semantyczne** (znajdowanie odpowiednich fragmentów dokumentów)
- **generatywną AI** (tworzenie odpowiedzi na podstawie znalezionego kontekstu)

Zamiast polegać na wiedzy wbudowanej w model, system **przeszukuje Twoje dokumenty** i odpowiada wyłącznie na ich podstawie.

---

## ✨ Funkcje

| Funkcja | Opis |
|---|---|
| 📄 Upload PDF | Wgrywanie wielu raportów finansowych jednocześnie |
| 🔍 Wyszukiwanie semantyczne | Qdrant + OpenAI Embeddings (text-embedding-3-small) |
| 💬 Historia rozmów | Kontekst zachowany przez całą sesję, ostatnie 6 tur |
| 📎 Cytaty źródłowe | Każda odpowiedź zawiera źródło (plik + strona) |
| 💰 Monitoring kosztów | Śledzenie tokenów i kosztów API w czasie rzeczywistym |
| 📊 Langfuse | Observability każdego wywołania LLM |
| 🤖 Multi-model | GPT-4o-mini (szybki/tani) lub GPT-4o (dokładny) |

---

## 🏗️ Architektura

```
PDF Upload
    │
    ▼
Text Extraction (PyPDF2)
    │
    ▼
Chunking (500 znaków, 100 overlap)
    │
    ▼
Embeddings (text-embedding-3-small)
    │
    ▼
Vector Store (Qdrant in-memory)
    │
    ▼
Query → Semantic Search → Top-K chunks
    │
    ▼
LLM (GPT-4o/GPT-4o-mini) + Chat History
    │
    ▼
Answer + Sources + Cost Tracking (Langfuse)
```

---

## 🚀 Uruchomienie lokalne

```bash
# 1. Klonuj repozytorium
git clone https://github.com/skwarlinski/finance-rag.git
cd finance-rag

# 2. Utwórz środowisko
conda create -n finance-rag python=3.10
conda activate finance-rag

# 3. Zainstaluj zależności
pip install -r requirements.txt

# 4. Skonfiguruj klucze API
cp .streamlit/secrets.toml.template .streamlit/secrets.toml
# Uzupełnij swoje klucze w secrets.toml

# 5. Uruchom aplikację
streamlit run app.py
```

---

## ☁️ Deploy na Streamlit Cloud

1. Wgraj repo na GitHub
2. Wejdź na [share.streamlit.io](https://share.streamlit.io)
3. Połącz z repozytorium, ustaw `app.py` jako główny plik
4. W sekcji **Secrets** wklej zawartość `.streamlit/secrets.toml.template` z uzupełnionymi kluczami
5. Kliknij **Deploy** 🚀

---

## 🔑 Wymagane klucze API

| Klucz | Gdzie pobrać | Wymagany |
|---|---|---|
| `OPENAI_API_KEY` | [platform.openai.com](https://platform.openai.com) | ✅ Tak |
| `LANGFUSE_PUBLIC_KEY` | [cloud.langfuse.com](https://cloud.langfuse.com) | ⚪ Opcjonalnie |
| `LANGFUSE_SECRET_KEY` | [cloud.langfuse.com](https://cloud.langfuse.com) | ⚪ Opcjonalnie |

---

## 💡 Przykładowe pytania

Po wgraniu raportu rocznego możesz zapytać:
- _„Jaki był przychód netto w 2023 roku?"_
- _„Porównaj EBITDA rok do roku"_
- _„Jakie są główne ryzyka opisane w raporcie?"_
- _„Ile wynosiły koszty operacyjne?"_
- _„Podsumuj wyniki segmentu X"_

---

## 🛠️ Stack technologiczny

- **Frontend:** Streamlit
- **LLM:** OpenAI GPT-4o / GPT-4o-mini
- **Embeddings:** OpenAI text-embedding-3-small
- **Vector DB:** Qdrant (in-memory)
- **PDF parsing:** PyPDF2
- **Monitoring:** Langfuse
- **Deployment:** Streamlit Cloud

---

## 📁 Struktura projektu

```
finance-rag/
├── app.py                    # Główna aplikacja Streamlit
├── requirements.txt
├── .gitignore
├── .streamlit/
│   ├── config.toml           # Konfiguracja motywu
│   └── secrets.toml.template # Szablon kluczy API
└── src/
    ├── __init__.py
    ├── rag_pipeline.py       # Core RAG logic (embedding, search, LLM)
    ├── chat_history.py       # Zarządzanie historią rozmów
    ├── cost_tracker.py       # Monitoring kosztów tokenów
    └── style.css             # Custom dark financial theme
```

---

*Projekt stworzony jako część portfolio Data Science / AI.*  
*Autor: Hubert Skwarliński — [LinkedIn](https://www.linkedin.com/in/hubert-skwarlinski-895437368/) | [GitHub](https://github.com/skwarlinski)*
