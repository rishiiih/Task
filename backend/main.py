from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil
from typing import List, Dict, Any
from pydantic import BaseModel
from engine import agent_executor, system_prompt
from core import process_pdf, delete_policy_from_db

app = FastAPI(title="AarogyaAid API")

# Professional Standard: CORS Configuration allows the Next.js frontend to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to your frontend domain
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Schemas (Strictly enforcing the 6-field rule) ---
class UserProfile(BaseModel):
    name: str
    age: int
    lifestyle: str
    conditions: List[str]
    income: str
    city: str

class ChatRequest(BaseModel):
    profile: UserProfile
    message: str
    history: List[Dict[str, str]] = [] # Expecting [{"role": "user", "content": "hi"}] format

# --- Admin Endpoints (Secure) ---
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "aarogya_secret_2026")

def verify_admin(auth_token: str):
    if auth_token != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid Admin Token")

@app.post("/admin/upload")
async def upload_policy(file: UploadFile = File(...), x_admin_token: str = Header(None)):
    verify_admin(x_admin_token)
    
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)
    file_path = f"data/{file.filename}"
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Process for RAG
    try:
        process_pdf(file_path, file.filename)
        return {"message": f"Policy {file.filename} successfully uploaded and indexed into Vector DB."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")

@app.delete("/admin/policy/{filename}")
async def delete_policy(filename: str, x_admin_token: str = Header(None)):
    verify_admin(x_admin_token)
    
    # Professional Thinking: Handle both the file system and Vector DB to meet the strict deletion requirement
    try:
        delete_policy_from_db(filename)
        file_path = f"data/{filename}"
        if os.path.exists(file_path):
            os.remove(file_path)
        return {"message": f"Policy {filename} completely deleted from system and Vector DB."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete policy: {str(e)}")

# --- User Endpoints (The Recommendation Engine) ---
@app.post("/recommend")
async def get_recommendation(request: ChatRequest):
    # We inject the 6-field profile into the prompt context to maintain Session Memory
    profile_str = (
        f"User Profile Details -> Name: {request.profile.name}, Age: {request.profile.age}, "
        f"Lifestyle: {request.profile.lifestyle}, Pre-existing Conditions: {', '.join(request.profile.conditions)}, "
        f"Income Band: {request.profile.income}, City Tier: {request.profile.city}."
    )
    
    prompt_input = f"{profile_str}\n\nUser Message: {request.message}"
    
    # LangGraph expects a list of tuples for messages: [("user", "..."), ("assistant", "...")]
    formatted_messages = [("system", system_prompt)]
    for msg in request.history:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        formatted_messages.append((role, content))
        
    # Append the current prompt
    formatted_messages.append(("user", prompt_input))
    
    try:
        # Modern LangGraph invocation
        response = agent_executor.invoke({"messages": formatted_messages})
        
        # LangGraph returns the full conversation state; we extract the last message content
        answer = response["messages"][-1].content
        return {"answer": answer}
        
    except Exception as e:
        print(f"Agent Error: {e}")
        raise HTTPException(status_code=500, detail="AI Agent encountered an error. Please try again.")

if __name__ == "__main__":
    import uvicorn
    # Run the server
    uvicorn.run(app, host="0.0.0.0", port=8000)