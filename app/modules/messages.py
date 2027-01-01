"""Public conversation data. Never retain provider payloads or document metadata."""

from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field

from app.config import ProjectId, Text


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["question"]
    project_id: ProjectId | None = None
    expected_full: bool = False
    conversation_id: Text
    client_message_id: Text = Field(max_length=128)
    text: Text = Field(min_length=3)


class Summary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["summary"]
    style: Literal["bullet"]
    expected_full: bool = False
    conversation_id: Text
    client_message_id: Text = Field(max_length=128)


class Source(BaseModel):
    label: Literal["Resume", "Candidate notes"]
    url: Literal["/resume"] | None


def public_sources(documents: list[Document]) -> list[Source]:
    result: list[Source] = []
    for doc in documents:
        if not isinstance(doc, Document) or not doc.page_content.strip():
            continue
        name = doc.metadata.get("source")
        if name == "cv":
            source = Source(label="Resume", url="/resume")
        elif name == "about_me":
            source = Source(label="Candidate notes", url=None)
        else:
            continue
        if source not in result:
            result.append(source)
    return result


class ReviewStatus(BaseModel):
    mode: Literal["stats", "questions", "full"] = "stats"
    questions: list[str] = []
    full: bool = False


class Turn(BaseModel):
    type: Literal["answer", "summary"]
    request_id: str
    client_message_id: str | None = None
    project_id: ProjectId | None = None
    question: str
    text: str
    sources: list[Source]
