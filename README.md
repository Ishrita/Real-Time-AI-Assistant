# Real-Time AI Assistant (RAG + LangChain)

A conversational AI assistant that answers questions using **live web search** instead of a frozen training dataset — built entirely with free, open-source tools running on your own machine.

This is "Real-Time RAG": instead of retrieving from a static vector database of your own documents, the retriever is a live DuckDuckGo web search. Every question triggers a fresh search, and the results are handed to a local LLM as grounding context before it answers.

```
User question
      ↓
DuckDuckGo web search (live, real-time)
      ↓
Search results become "context"
      ↓
Context + question → Prompt Template
      ↓
Local LLM (Llama 3, via Ollama) answers using ONLY that context
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| **Ollama** | Runs the LLM locally on your machine |
| **Llama 3 8B** | The model answering your questions |
| **LangChain** (LCEL) | Chains the search → prompt → LLM steps together |
| **DuckDuckGo Search** | Free, no-API-key web search tool |

No OpenAI or Google paid APIs. No API keys. Everything runs locally.

---

## Requirements

- Windows, macOS, or Linux
- Python 3.9+
- ~8 GB RAM recommended for Llama 3 8B (CPU-only works, just slower; a GPU speeds it up)

---

## Project Structure

```
realtime_rag_assistant/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
└── assistant.py
```

---

## Setup

### 1. Install Ollama and pull Llama 3

Install from [ollama.com](https://ollama.com), then in your terminal:

```bash
ollama pull llama3:8b
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate     # Mac/Linux
venv\Scripts\activate        # Windows
```

### 3. Install dependencies

```bash
pip install langchain langchain_community langchain_ollama duckduckgo-search
```

### 4. Run it

Make sure Ollama is running in the background, then:

```bash
python assistant.py
```

Type your questions. Type `exit` or `quit` to end the chat.

---

## Example

```
🤖 Hello! I'm a real-time AI assistant. What's new?
You: what are the latest developments in AI regulation?
🤖 Thinking...
🤖: [answer grounded in live search results]
You: exit
🤖 Goodbye!
```

---

## How It Works

### 1. The LLM and the search tool
```python
llm = Ollama(model="llama3:8b")
search = DuckDuckGoSearchRun()
```
Two independent pieces: a local model to reason and write, and a tool to fetch current information.

### 2. The prompt template
The prompt explicitly instructs the model to answer using **only** the provided search results, and to admit when it can't find an answer rather than guessing. This is the guardrail against hallucination — the model is grounded to what was actually retrieved, not free to invent facts.

### 3. The chain (LCEL)
```python
chain = (
    RunnablePassthrough.assign(
        context=lambda x: search.run(x["question"])
    )
    | prompt
    | llm
)
```
`RunnablePassthrough.assign` is the key mechanic: it takes the input dictionary (`{"question": ...}`), keeps it intact, and adds a new `context` key by running the search tool on the question. The enriched dictionary then flows into the prompt template, and the fully formatted prompt flows into the LLM. The `|` pipe operator is LangChain's expression language (LCEL) for chaining steps together.

### 4. The chat loop
A simple `while True` loop takes user input, invokes the chain, and prints the response — until the user types `exit` or `quit`.

---

## Real-Time RAG vs. Classic RAG

This project uses **live web search** as the retriever, which is great for current events and general questions. If you instead want an assistant that answers from **your own documents** (PDFs, notes, internal docs), that's classic RAG — same pattern, but the retriever is a local vector database (like ChromaDB) built from your files instead of a web search.

---

## Customization Ideas

- Swap `llama3:8b` for Mistral or any other Ollama-supported model
- Swap DuckDuckGo for a different search tool/API
- Add conversation memory so follow-up questions retain context
- Combine this with a vector database (ChromaDB) for a hybrid assistant that searches both your documents AND the live web
- Add source citations by having the search tool return URLs alongside snippets

---

## Credit

Based on the tutorial ["Build a Real-Time AI Assistant Using RAG + LangChain"](https://amanxai.com/2025/11/18/build-a-real-time-ai-assistant-using-rag-langchain/) by Aman Kharwal.
