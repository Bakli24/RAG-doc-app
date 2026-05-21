import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from transformers import pipeline

load_dotenv()

qa_pipeline = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    max_new_tokens=80
)

# ================= CONFIG =================
FAISS_PATH = "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ================= GLOBAL LOAD (IMPORTANT) =================
print("Loading embeddings + FAISS once...")

embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

vectorstore = None
retriever = None

if os.path.exists(FAISS_PATH):
    vectorstore = FAISS.load_local(
        FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

print("RAG system ready")

# ================= SIMPLE CACHE =================
cache = {}

#===============CREATE VECTOR STORE===============
def create_vector_store():
    # Load PDF
    loader = PyPDFLoader("data/Random-Drug-Testing.pdf")
    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    cleaned_docs = []

    for doc in documents:
        text = doc.page_content

        # ❌ remove junk patterns
        if "Revision History" in text:
            continue
        if "Published Policies" in text:
            continue
        if "Version Number" in text:
            continue

        # remove very small or useless chunks
        if len(text.strip()) < 100:
            continue

        cleaned_docs.append(doc)

    docs = text_splitter.split_documents(cleaned_docs)

    # Store in FAISS
    vectorstore = FAISS.from_documents(docs, embeddings)
    # Save locally
    vectorstore.save_local(FAISS_PATH)

    return "Vector store created successfully"

# ================= CLEANING =================
def extract_final_answer(text: str):
    if "Final Answer:" in text:
        return text.split("Final Answer:")[-1].strip().split("\n")[0]
    return text.strip().split("\n")[0]

# ==============================GET ANSWER==============================
#RETRIEVE 
def get_answer(question: str):
    global retriever

    # CACHE CHECK
    if question in cache:
        return {"answer": cache[question], "source": "cache"}

    if not retriever:
        return {"error": "Vector store not loaded"}

    # RETRIEVE
    docs = retriever.invoke(question)
    filtered_docs = []

    for doc in docs:
        text = doc.page_content.lower()
        
        # remove noisy chunks
        if "revision history" in text:
            continue
        if "published policies" in text:
            continue
        if len(text.strip()) < 50:
            continue
    
        filtered_docs.append(doc)

    docs = filtered_docs if filtered_docs else docs

    # REMOVE DUPLICATES (optional upgrade)
    unique_docs = list({doc.page_content: doc for doc in docs}.values())

    # Limit context size
    MAX_CHUNKS = 3
    unique_docs = unique_docs[:MAX_CHUNKS]

    # Build context from unique docs
    context = "\n\n".join([doc.page_content for doc in unique_docs])  
    
    # DEBUG
    print("\n=== TOP DOCS ===")
    for i, d in enumerate(unique_docs):
        print(f"\n--- DOC {i} ---\n{d.page_content[:200]}") 
    print("\n=== QUESTION ===\n", question)
    print("\n=== CONTEXT ===\n", context[:800])
    
    # CLEAN PROMPT (IMPORTANT)
    prompt = f"""
    You are a helpful assistant.

    Answer the question using ONLY the context below.
    Give a clear, complete sentence. Do not repeat the question.
    Do not include the words 'Context' or 'Question' in your answer.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    # LLM Call
    result = qa_pipeline(prompt, max_new_tokens=100, do_sample=False)[0]["generated_text"]
    print("\n=== RAW MODEL OUTPUT ===\n", result)

    answer = extract_final_answer(result)
    # fallback
    if not answer:
        answer = "I don't know"

    print("\n=== FINAL EXTRACTED ANSWER ===\n", answer)
    return {"answer": answer, "source": "llm"}

# ================= CLEANING =================
def extract_final_answer(text: str):
    if not text:
        return None

    if "Answer:" in text:
        return text.split("Answer:")[-1].strip()

    lines = [line.strip() for line in text.split("\n") if line.strip()]

    return lines[-1] if lines else None
    
# ==============================ADD NEW PDF (WITHOUT DELETING OLD)=====================

def ingest_pdf(file_path: str):
    global vectorstore, retriever
    
    # Load PDF
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # Split
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )
    docs = text_splitter.split_documents(documents)

    if vectorstore:
        vectorstore.add_documents(docs)
    else:
        vectorstore = FAISS.from_documents(docs, embeddings)

    vectorstore.save_local(FAISS_PATH)

    # refresh retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    return "PDF ingested successfully"
