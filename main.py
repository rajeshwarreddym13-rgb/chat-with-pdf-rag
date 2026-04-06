
import os
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

vector_store = None
chat_history = []

@app.post("/upload/")
async def upload_pdf(file: UploadFile = File(...)):
    global vector_store

    with open("temp.pdf", "wb") as f:
        f.write(await file.read())

    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(texts, embeddings)

    return {"message": "PDF processed successfully"}

@app.get("/ask/")
def ask_question(query: str):
    global vector_store, chat_history

    if vector_store is None:
        return {"error": "Upload a PDF first"}

    docs = vector_store.similarity_search(query)
    context = " ".join([doc.page_content for doc in docs])

    llm = ChatOpenAI()

    response = llm.predict(
        f"You are a helpful assistant. Answer ONLY from context.\nContext:{context}\nQuestion:{query}"
    )

    chat_history.append({"question": query, "answer": response})

    return {
        "answer": response,
        "source": docs[0].page_content[:300],
        "history": chat_history
    }
