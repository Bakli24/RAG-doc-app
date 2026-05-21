from fastapi import FastAPI, UploadFile, File
import os
import shutil 
from app.rag_pipeline import get_answer, ingest_pdf

app = FastAPI()
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

from pydantic import BaseModel

class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    answer: str
    source: str

# ================= HEALTH =================
@app.get("/")
def home():
    return {"message": "RAG app is running"}

# ================= UPLOAD =================
@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = ingest_pdf(file_path)

    return {"message": result}

# ================= ASK =================
@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    return get_answer(request.question)

