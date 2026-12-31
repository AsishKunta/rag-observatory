"""Response schemas for API responses with citation support."""

from pydantic import BaseModel, Field


class Source(BaseModel):
    """Source citation for a retrieved document chunk."""

    document: str = Field(..., description="Filename of the source document")
    page: int | None = Field(default=None, description="Page of the PDF, counting from 1, or null when it is not known")
    chunk_id: str = Field(..., description="Identifier of the chunk within the document")
    score: float = Field(default=0.0, description="Embedding similarity to the question (0.0 to 1.0)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "document": "java_guide.txt",
                "page": 3,
                "chunk_id": "chunk_12",
                "score": 0.91,
            }
        }
    }


class AnswerResponse(BaseModel):
    """An answer with the names of its source documents."""

    answer: str = Field(..., description="Generated or retrieved answer")
    sources: list[str] = Field(default_factory=list, description="Names of the source documents")
    retrieval: str = Field(default="semantic", description="Retrieval method used (semantic, semantic+llm)")
    similarity: float = Field(default=0.0, description="Embedding similarity of the best chunk, not a probability")


class AskResponse(AnswerResponse):
    """Response for POST /ask endpoint with answer and citations."""

    citations: list[Source] = Field(default_factory=list, description="List of source citations")

    model_config = {
        "json_schema_extra": {
            "example": {
                "answer": "Java is a general-purpose programming language...",
                "sources": ["java_guide.txt", "java_memory.txt"],
                "citations": [
                    {
                        "document": "java_guide.txt",
                        "page": 3,
                        "chunk_id": "chunk_12",
                        "score": 0.91,
                    },
                    {
                        "document": "java_memory.txt",
                        "page": None,
                        "chunk_id": "chunk_8",
                        "score": 0.87,
                    },
                ],
                "retrieval": "semantic+llm",
                "similarity": 0.91,
            }
        }
    }
