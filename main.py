from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from src.api.database import engine, Base, get_db
from src.api.models import InferenceLog
from src.api.schemas import InferenceRequest, InferenceResponse, FlagErrorRequest

Base.metadata.create_all(bind=engine)

app = FastAPI(title="LLM Feedback Loop API")

# Mock function for LLM Generation
def generate_response(prompt: str) -> str:
    # In reality, this would query vLLM or similar
    return f"Response to: {prompt}"

@app.post("/generate", response_model=InferenceResponse)
def generate(request: InferenceRequest, db: Session = Depends(get_db)):
    # Generate response
    response_text = generate_response(request.prompt)
    
    # Log to database
    log_entry = InferenceLog(
        prompt=request.prompt,
        response=response_text,
        pipeline=request.pipeline
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)
    
    return InferenceResponse(id=log_entry.id, response=response_text)

@app.post("/flag-error/{log_id}")
def flag_error(log_id: str, request: FlagErrorRequest, db: Session = Depends(get_db)):
    log_entry = db.query(InferenceLog).filter(InferenceLog.id == log_id).first()
    if not log_entry:
        raise HTTPException(status_code=404, detail="Log entry not found")
        
    log_entry.is_error = True
    log_entry.corrected_response = request.corrected_response
    db.commit()
    
    return {"message": "Error flagged successfully"}
