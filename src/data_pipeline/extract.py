import json
import os
from sqlalchemy.orm import Session
from src.api.database import SessionLocal
from src.api.models import InferenceLog

def extract_error_data(output_file: str = "data.jsonl"):
    db: Session = SessionLocal()
    
    # Pull all rows where is_error = True and corrected_response is not null and processed = False
    logs = db.query(InferenceLog).filter(
        InferenceLog.is_error == True,
        InferenceLog.corrected_response.isnot(None),
        InferenceLog.processed == False
    ).all()
    
    data = []
    for log in logs:
        data.append({
            "instruction": log.prompt,
            "output": log.corrected_response
        })
        # Mark as processed
        log.processed = True
        
    db.commit()
    db.close()
    
    if data:
        with open(output_file, "w") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")
        print(f"Extracted {len(data)} records to {output_file}")
        return True
    else:
        print("No new data to extract.")
        return False

if __name__ == "__main__":
    extract_error_data()
