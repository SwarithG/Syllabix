from dotenv import load_dotenv

from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# ---------- CONFIG ----------
load_dotenv()

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "syllabus"
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"

TOP_K = 8
FETCH_K = 30
LAMBDA_MULT = 0.5
# ----------------------------


def build_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL
    )

    client = QdrantClient(url=QDRANT_URL)

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings
    )

    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": TOP_K,
            "fetch_k": FETCH_K,
            "lambda_mult": LAMBDA_MULT
        }
    )


def main():
    retriever = build_retriever()

    llm = ChatAnthropic(
        model_name="claude-haiku-4-5-20251001",
        temperature=0.1,
        timeout=60,
        stop=None
    )

    prompt = ChatPromptTemplate.from_template(
        """You are a university course assistant.
Answer the question using ONLY the provided context.
Cite the source filename and page number after each answer.
Format: (source: filename.pdf, page X)
If the answer is not in the context, say "I don't know."

Context:
{context}

Question:
{question}
"""
    )

    chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    print("📚 Syllabus RAG Assistant")
    print("Type 'exit' to quit\n")

    while True:
        question = input(">>> ")

        if question.lower() in {"exit", "quit"}:
            break

        response = chain.invoke(question)

        print("\nANSWER:")
        print(response.content)
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
