"""Paper-scoped notes anchored to Unicode character offsets in the original pages."""
import json
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


class Anchor(BaseModel):
    page: int = Field(ge=1)
    start: int = Field(ge=0)
    quote: str = Field(min_length=1, max_length=12000)


class NoteText(BaseModel):
    claim: str = Field(default="", max_length=12000)
    comment: str = Field(default="", max_length=12000)


class NewNote(NoteText):
    anchors: list[Anchor] = Field(min_length=1, max_length=32)


def notes_router(library, store):
    router = APIRouter(prefix="/api/papers/{paper_id}/notes")

    @router.get("")
    def list_notes(paper_id: str):
        library.paper(paper_id)
        with store.connect() as db:
            rows = db.execute("SELECT id,anchors,claim,comment FROM paper_notes WHERE paper_id=? ORDER BY rowid DESC",
                              (paper_id,))
            return [{**dict(row), "anchors": json.loads(row["anchors"])} for row in rows]

    @router.post("", status_code=201)
    def add_note(paper_id: str, note: NewNote):
        pages = {p["page"]: p["text"] for p in library.reader_pages(paper_id)}
        for anchor in note.anchors:
            source = pages.get(anchor.page, "")
            if not anchor.quote.strip() or source[anchor.start:anchor.start + len(anchor.quote)] != anchor.quote:
                raise HTTPException(422, "摘录与该页原文不一致，请重新选择。")
        note_id = uuid4().hex
        anchors = json.dumps([a.model_dump() for a in note.anchors], ensure_ascii=False)
        with store.connect() as db:
            db.execute("INSERT INTO paper_notes(id,paper_id,anchors,claim,comment) VALUES (?,?,?,?,?)",
                       (note_id, paper_id, anchors, note.claim.strip(), note.comment.strip()))
        return {"id": note_id}

    @router.patch("/{note_id}")
    def edit_note(paper_id: str, note_id: str, note: NoteText):
        with store.connect() as db:
            updated = db.execute("UPDATE paper_notes SET claim=?, comment=? WHERE paper_id=? AND id=?",
                                 (note.claim.strip(), note.comment.strip(), paper_id, note_id))
            if not updated.rowcount:
                raise KeyError(note_id)
        return {"id": note_id}

    @router.delete("/{note_id}")
    def delete_note(paper_id: str, note_id: str):
        with store.connect() as db:
            if not db.execute("DELETE FROM paper_notes WHERE paper_id=? AND id=?", (paper_id, note_id)).rowcount:
                raise KeyError(note_id)
        return {"deleted": True}

    return router
