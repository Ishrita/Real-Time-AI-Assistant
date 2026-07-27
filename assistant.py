"""
Real-Time AI Assistant using RAG + LangChain.

Instead of relying on an LLM's frozen training data, this assistant searches
the live web (via DuckDuckGo) for every question, then feeds those search
results into a local LLM (Llama 3, via Ollama) as grounding context.

100% free, 100% local — no paid APIs, no API keys required.

Run with: python assistant.py
See README.md for full setup steps.
"""

from langchain_community.llms import Ollama
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# --- Step 1: Initialize the LLM and the search tool ---

# Llama 3 8B, running locally via Ollama
llm = Ollama(model="llama3:8b")

# DuckDuckGo web search — no API key needed
search = DuckDuckGoSearchRun()

# --- Step 2: Define the prompt template ---

prompt = ChatPromptTemplate.from_template(
    """You are a helpful AI assistant. You must answer the user's question
    based *only* on the following search results. If the search results
    are empty or do not contain the answer, say 'I could not find
    any information on that.'

    Search Results:
    {context}

    Question:
    {question}
    """
)

# --- Step 3: Build the RAG chain using LCEL ---

chain = (
    RunnablePassthrough.assign(
        # "context" is a new key added to the dictionary.
        # Its value is the output of running the search tool
        # with the original "question" as input.
        context=lambda x: search.run(x["question"])
    )
    | prompt  # the dictionary (now with 'context' and 'question') is piped into the prompt
    | llm     # the formatted prompt is piped into the LLM
)


def main():
    print(" Hello! I'm a real-time AI assistant. What's new?")
    while True:
        try:
            user_query = input("You: ")
            if user_query.lower() in ["exit", "quit"]:
                print(" Goodbye!")
                break

            print(" Thinking...")

            # This one line runs the entire RAG process:
            # search -> build context -> format prompt -> ask the LLM
            response = chain.invoke({"question": user_query})

            print(f": {response}")

        except Exception as e:
            print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()
