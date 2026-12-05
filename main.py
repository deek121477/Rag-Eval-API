
from fastapi import FastAPI
from pydantic import BaseModel
from rag import answer_question

app=FastAPI(title="RAG Eval API")

class AskRequest(BaseModel):
    question:str
    k:int=4


#Server is live or not
@app.get("/health")
def health():
    return {"status":"OK"}


@app.post("/ask")
def ask(request:AskRequest):
    return answer_question(request.question, request.k)

