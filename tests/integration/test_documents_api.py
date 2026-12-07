"""Integration tests for Module 1 FastAPI endpoints."""

from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from tests.conftest import build_academic_pdf_bytes


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "MATLP_AI_TEST"


def test_upload_and_retrieve_document_lifecycle(client: TestClient) -> None:
    pdf_bytes = build_academic_pdf_bytes()
    upload_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("course_unit1.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 201
    payload = upload_resp.json()
    doc_id = payload["document_id"]
    assert payload["page_count"] == 2
    assert payload["validation_report"]["is_valid"] is True

    # List documents
    list_resp = client.get("/api/v1/documents")
    assert list_resp.status_code == 200
    list_body = list_resp.json()
    assert list_body["total"] == 1
    assert list_body["documents"][0]["document_id"] == doc_id

    # Fetch normalized document
    doc_resp = client.get(f"/api/v1/documents/{doc_id}")
    assert doc_resp.status_code == 200
    doc_body = doc_resp.json()
    assert doc_body["document_id"] == doc_id
    assert len(doc_body["assets"]) == 1
    asset_id = doc_body["assets"][0]["asset_id"]

    # Fetch page 1
    page_resp = client.get(f"/api/v1/documents/{doc_id}/pages/1")
    assert page_resp.status_code == 200
    assert page_resp.json()["page_number"] == 1

    # Fetch extracted image asset
    asset_resp = client.get(f"/api/v1/documents/{doc_id}/assets/{asset_id}")
    assert asset_resp.status_code == 200
    assert asset_resp.headers["content-type"].startswith("image/")
    assert len(asset_resp.content) > 0

    # Fetch job status
    job_resp = client.get(f"/api/v1/documents/{doc_id}/job")
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "completed"

    # Delete document cleanly
    del_resp = client.delete(f"/api/v1/documents/{doc_id}")
    assert del_resp.status_code == 200
    del_body = del_resp.json()
    assert del_body["deleted"] is True
    assert del_body["deleted_files"] >= 2

    after_del = client.get(f"/api/v1/documents/{doc_id}")
    assert after_del.status_code == 404


def test_upload_error_responses(client: TestClient) -> None:
    # Unsupported format
    bad_ext = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"plain text", "text/plain")},
    )
    assert bad_ext.status_code == 415
    assert bad_ext.json()["error_code"] == "unsupported_format"

    # Corrupted DOCX
    bad_docx = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.docx", b"PK\x03\x04fake", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert bad_docx.status_code == 422
    assert bad_docx.json()["error_code"] == "corrupted_document"

    # Corrupted PDF
    bad_pdf = client.post(
        "/api/v1/documents/upload",
        files={"file": ("broken.pdf", b"%PDF-1.7 corrupted", "application/pdf")},
    )
    assert bad_pdf.status_code == 422
    assert bad_pdf.json()["error_code"] == "corrupted_document"

    # Non-existent document
    missing = client.get("/api/v1/documents/doc_does_not_exist")
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "not_found"


def test_concurrent_uploads_produce_isolated_documents(client: TestClient) -> None:
    pdf_bytes = build_academic_pdf_bytes()

    def _upload(idx: int) -> str:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": (f"concurrent_{idx}.pdf", pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 201
        return resp.json()["document_id"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        doc_ids = list(pool.map(_upload, range(5)))

    assert len(set(doc_ids)) == 5
    list_resp = client.get("/api/v1/documents")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 5
