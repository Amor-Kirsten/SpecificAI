import os
import uvicorn
from fastapi import FastAPI, Request, File, UploadFile, Header, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from io import BytesIO

from vector_store import SimpleVectorStore, chunk_text
from openai import OpenAI

app = FastAPI(title="DocuMind AI Backend")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# Initialize Vector Store
INDEX_PATH = os.path.join(BASE_DIR, "vector_index.json")
store = SimpleVectorStore(storage_path=INDEX_PATH)

def get_api_key(x_openai_key: Optional[str] = Header(None)) -> str:
    """
    Retrieve OpenAI API key from custom header or system environment variables.
    """
    key = x_openai_key
    if not key or key.strip() == "":
        key = os.environ.get("OPENAI_API_KEY")
    return key

# Parsing helper
def extract_text(filename: str, content: bytes) -> str:
    ext = filename.split(".")[-1].lower()
    if ext in ["txt", "md", "csv", "json"]:
        return content.decode("utf-8", errors="ignore")
    elif ext == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(content))
        text = ""
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
        return text
    elif ext in ["docx"]:
        import docx
        doc = docx.Document(BytesIO(content))
        text = ""
        for para in doc.paragraphs:
            text += para.text + "\n"
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text += cell.text + " "
                text += "\n"
        return text
    else:
        raise ValueError(f"Unsupported file type: {ext}")

class QueryRequest(BaseModel):
    query: str
    model: str = "gpt-4o-mini"
    system_prompt: str = "You are a helpful AI assistant."
    temperature: float = 0.7

@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    x_openai_key: Optional[str] = Header(None)
):
    key = get_api_key(x_openai_key)
    if not key:
        raise HTTPException(
            status_code=400,
            detail="OpenAI API Key not found. Please provide it in the settings panel or set the OPENAI_API_KEY environment variable."
        )
    
    try:
        content = await file.read()
        text = extract_text(file.filename, content)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read file: {str(e)}")
    
    if not text.strip():
        raise HTTPException(status_code=400, detail="The file seems to be empty or contains no readable text.")

    # Chunk the text
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No text chunks generated.")

    # Embed and add to vector store
    try:
        client = OpenAI(api_key=key)
        embeddings = []
        batch_size = 50
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            response = client.embeddings.create(
                input=batch,
                model="text-embedding-3-small"
            )
            embeddings.extend([item.embedding for item in response.data])
            
        store.add_document(file.filename, chunks, embeddings)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OpenAI embedding generation failed: {str(e)}")

    return {"filename": file.filename, "chunks_count": len(chunks), "status": "success"}

@app.post("/api/query")
async def query_documents(
    request_data: QueryRequest,
    x_openai_key: Optional[str] = Header(None)
):
    key = get_api_key(x_openai_key)
    if not key:
        raise HTTPException(
            status_code=400,
            detail="OpenAI API Key not found. Please provide it in the settings panel or set the OPENAI_API_KEY environment variable."
        )
    
    # 1. Embed query
    try:
        client = OpenAI(api_key=key)
        resp = client.embeddings.create(
            input=[request_data.query],
            model="text-embedding-3-small"
        )
        query_emb = resp.data[0].embedding
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OpenAI embedding generation for query failed: {str(e)}")

    # 2. Search index
    results = store.search(query_emb, top_k=5)
    
    # 3. Construct prompt
    context = ""
    for idx, r in enumerate(results):
        context += f"Source #{idx+1}: {r['doc_name']} (Chunk {r['chunk_index'] + 1}):\n{r['text']}\n\n"
    
    if not context:
        context = "No documents uploaded or no relevant matches found in documents."
    
    full_system_prompt = (
        f"{request_data.system_prompt}\n\n"
        "CONTEXT FROM DOCUMENTS:\n"
        f"{context}\n"
        "INSTRUCTIONS:\n"
        "Answer the user's query based ONLY on the context provided above. If the context does not contain the answer, "
        "or if there are no sources, state clearly that you cannot find the answer in the uploaded documents. "
        "Be direct, accurate, and do not make up any information outside of the context."
    )
    
    # 4. Generate answer
    try:
        messages = [
            {"role": "system", "content": full_system_prompt},
            {"role": "user", "content": request_data.query}
        ]
        completion = client.chat.completions.create(
            model=request_data.model,
            messages=messages,
            temperature=request_data.temperature
        )
        answer = completion.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OpenAI Chat Completion failed: {str(e)}")

    return {
        "answer": answer,
        "sources": [
            {
                "doc_name": r["doc_name"],
                "text": r["text"],
                "similarity": round(r["similarity"], 4)
            } for r in results
        ]
    }

@app.get("/api/documents")
async def list_documents():
    return store.get_documents_summary()

@app.delete("/api/documents")
async def delete_document(name: str):
    success = store.delete_document(name)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found in index.")
    return {"status": "success", "message": f"Document '{name}' deleted."}

@app.post("/api/clear")
async def clear_index():
    store.clear()
    return {"status": "success", "message": "Index cleared."}

@app.get("/api/status")
async def get_status(x_openai_key: Optional[str] = Header(None)):
    key = get_api_key(x_openai_key)
    return {
        "has_env_key": os.environ.get("OPENAI_API_KEY") is not None,
        "key_provided": key is not None and key.strip() != ""
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
