from pydantic import BaseModel
from typing import List, Optional


# --- Basic Section Structure ---
class Section(BaseModel):
    title: str
    content: str


# --- Cover Page ---
class CoverPage(BaseModel):
    title: str
    student_name: str
    degree: str
    department: str
    university: str
    year: Optional[str] = None


# --- Full Thesis Model ---
class Thesis(BaseModel):
    topic: str
    cover_page: CoverPage

    certificate: Optional[str] = None
    acknowledgement: Optional[str] = None
    abstract: Optional[str] = None

    table_of_contents: Optional[List[str]] = None
    list_of_figures: Optional[List[str]] = None
    list_of_tables: Optional[List[str]] = None
    abbreviations: Optional[List[str]] = None

    # Main sections (dynamic)
    sections: List[Section]

    references: Optional[List[str]] = None
    appendix: Optional[str] = None


# --- Create Request ---
class ThesisCreate(BaseModel):
    topic: str
    student_name: str
    degree: str
    department: str
    university: str
    model: Optional[str] = "llama3.1:8b"


# --- API Response ---
class ThesisResponse(BaseModel):
    id: int
    thesis: Thesis
    download_link: Optional[str] = None

    class Config:
        from_attributes = True