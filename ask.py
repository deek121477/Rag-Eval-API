from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_anthropic import ChatAnthropic

load_dotenv()

# 1. Wahi embedding model jo ingest mein use kiya tha
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Saved FAISS index load karo
vector_store = FAISS.load_local(
    "faiss_index", embeddings, allow_dangerous_deserialization=True
)

# 3. User se sawaal lo
question = input("Your question: ")

# 4. Sawaal ke sabse paas wale 4 chunks dhoondho
docs = vector_store.similarity_search(question, k=4)
for i, doc in enumerate(docs,1):
    print(f"\n---Chunk{i}--")
    print(doc.page_content[:300])
context = "\n\n".join(doc.page_content for doc in docs)

# 5. Claude ko context + sawaal bhejo
llm = ChatAnthropic(model="claude-haiku-5-5")
prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}"""

response = llm.invoke(prompt)

# 6. Jawab aur sources dikhao
if isinstance(response.content, str):
    answer = response.content
else:
    answer = "".join(
        block.get("text", "") for block in response.content if block.get("type") == "text"
    )
print("\nAnswer:\n", answer)
print("\nSources:")
for doc in docs:
    print("-", doc.metadata.get("source"), "page", doc.metadata.get("page"))