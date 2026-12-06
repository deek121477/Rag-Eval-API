import json
from ragas import EvaluationDataset, evaluate
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings
from rag import answer_question
from ragas.run_config import RunConfig

# 1. Test set padho
with open("eval/testset.json") as f:
    tests = json.load(f)

# 2. Har sawaal apne RAG se poocho
rows = []
for t in tests:
    result = answer_question(t["question"])
    rows.append({
        "user_input": t["question"],
        "retrieved_contexts": result["contexts"],
        "response": result["answer"],
        "reference": t["ground_truth"],
    })
def claude_finished(response):
    # Claude ka jawab poora hua toh hum maan lete hain finished hai
    return True
# 3. Judge: Claude + free embeddings
judge = LangchainLLMWrapper(
    ChatAnthropic(model="claude-haiku-5-5", max_tokens=4096),
    bypass_temperature=True,
    is_finished_parser=claude_finished,
)
emb = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
)
run_config=RunConfig(max_workers=2, timeout=180),

# 4. Evaluate
scores = evaluate(
    EvaluationDataset.from_list(rows),
    metrics=[
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        Faithfulness(),
        ResponseRelevancy(),
    ],
    llm=judge,
    embeddings=emb,
)
print(scores)
scores.to_pandas().to_csv("eval/results.csv", index=False)