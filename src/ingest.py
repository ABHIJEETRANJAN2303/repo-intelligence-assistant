import os

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    REPO_PATH,
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL
)


def load_cpp_files():
    documents = []

    for root, _, files in os.walk(REPO_PATH):

        if "build" in root.split(os.sep):
            continue

        for file_name in files:

            if not file_name.endswith(
                (".cpp", ".hpp", ".h", ".cc")
            ):
                continue

            file_path = os.path.join(root, file_name)

            try:
                with open(
                    file_path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    content = file.read()

                documents.append(
                    {
                        "content": content,
                        "source": file_path
                    }
                )

            except Exception as error:
                print(
                    f"Skipping {file_path}: {error}"
                )

    return documents


def main():

    documents = load_cpp_files()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    texts = []
    metadatas = []

    for document in documents:

        chunks = splitter.split_text(
            document["content"]
        )

        for chunk in chunks:

            texts.append(chunk)

            metadatas.append(
                {
                    "source": document["source"]
                }
            )

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory=CHROMA_DB_PATH,
        collection_name=COLLECTION_NAME
    )

    print(
        f"Indexed {len(texts)} chunks"
    )


if __name__ == "__main__":
    main()