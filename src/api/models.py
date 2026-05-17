import uuid
from sqlalchemy import Column, String, Text, Boolean
from sqlalchemy.dialects.postgresql import UUID
from .database import Base

class InferenceLog(Base):
    __tablename__ = "inference_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    prompt = Column(Text, nullable=False)
    response = Column(Text, nullable=False)
    is_error = Column(Boolean, default=False, nullable=False)
    corrected_response = Column(Text, nullable=True)
    pipeline = Column(String, nullable=False, default="v1-base")
    processed = Column(Boolean, default=False, nullable=False)
