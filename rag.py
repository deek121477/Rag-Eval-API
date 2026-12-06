from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_anthropic import ChatAnthropic


load_dotenv()

embeddings=HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

vector_store=FAISS.load_local(
    "faiss_index",embeddings, allow_dangerous_deserialization=True
)
llm=ChatAnthropic(model="claude-haiku-5-5")

def answer_question(question: str, k: int = 4) -> dict:
    # 1. Paas wale chunks dhoondho
    docs = vector_store.similarity_search(question, k=k)
    context = "\n\n".join(doc.page_content for doc in docs)

    # 2. Grounded prompt
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}"""

    # 3. Claude se jawab
    response = llm.invoke(prompt)
    if isinstance(response.content, str):
        answer = response.content
    else:
        answer = "".join(
            block.get("text", "") for block in response.content if block.get("type") == "text"
        )

    # 4. Jawab + sources wapas bhejo
    sources = [
        {"file": doc.metadata.get("source"), "page": doc.metadata.get("page")}
        for doc in docs
    ]
    return {
        "answer": answer, 
        "sources": sources,
        "contexts":[doc.page_content for doc in docs],
        }