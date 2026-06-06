from langchain_chroma import Chroma
from langchain_ollama import (
    ChatOllama,
    OllamaEmbeddings
)

from config import (
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    LLM_MODEL
)


def main():

    question = input(
        "Question: "
    )

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    docs = vector_store.similarity_search(
        question,
        k=8
    )

    print("\nRetrieved Files")
    print("=" * 50)

    shown_files = set()

    for doc in docs:

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        if source not in shown_files:

            shown_files.add(source)

            print(source)

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    prompt = f"""
Repository Context:

{context}

Question:

{question}

Answer using only the repository context.
"""

    llm = ChatOllama(
        model=LLM_MODEL
    )

    response = llm.invoke(prompt)

    print("\n")
    print("=" * 50)
    print("FINAL ANSWER")
    print("=" * 50)

    print(response.content)


if __name__ == "__main__":
    main()