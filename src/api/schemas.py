from pydantic import BaseModel, UUID4
from typing import Optional

class InferenceRequest(BaseModel):
    prompt: str
    pipeline: Optional[str] = "v1-base"

class InferenceResponse(BaseModel):
    id: UUID4
    response: str

class FlagErrorRequest(BaseModel):
    corrected_response: str
