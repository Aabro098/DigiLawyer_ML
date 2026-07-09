from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from chatbot import load_vectorstore, answer_question

app = FastAPI(title="Legal Chatbot API")

vectorstore = load_vectorstore()


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    response: str


@app.get("/")
def home():
    return {"message": "Legal Chatbot API is running"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty",
        )

    answer = answer_question(vectorstore, question)
    print(f"Question: {question}\nAnswer: {answer}")

    return ChatResponse(response=answer)