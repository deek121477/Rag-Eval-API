from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
#from langchain_openai import OpenAIEmbeddings

# 1.) .env file se OpenAI key load karo
load_dotenv()

# 2.) data folder ki saare PDFs padho
loader=PyPDFDirectoryLoader("data")
documents=loader.load();
print(f"Loaded {len(documents)} pages")

# 3.) PDFs ko chunks mein kato
splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

chunks=splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

# 4.) Har chunk ka embedding (numbers) banao
#embeddings=OpenAIEmbeddings(model="text-embedding-3-small")
embeddings=HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

# 5.) FAISS index banao aur disk par save karo
vector_store=FAISS.from_documents(chunks, embeddings)
vector_store.save_local("faiss_index")
print("Saved FAISS index to faiss_index/")