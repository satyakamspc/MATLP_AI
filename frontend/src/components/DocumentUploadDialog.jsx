import React, { useState } from "react";
import { FileUp, Upload } from "lucide-react";
import { normalizeApiError } from "../api/client";
import { documentService } from "../api/services";
import { useToast } from "../contexts/ToastContext";
import { ErrorBanner } from "./FeedbackPrimitives";
import { FilenameText } from "./FilenameText";
import { ModalDialog } from "./ModalDialog";
export function DocumentUploadDialog({ open, onClose, onUploaded, pdfOnly = false }) {
    const { notify } = useToast();
    const [selectedFile, setSelectedFile] = useState(null);
    const [deduplicate, setDeduplicate] = useState(false);
    const [uploading, setUploading] = useState(false);
    const [error, setError] = useState(null);
    const handleSubmit = async (e) => {
        e.preventDefault();
        if (!selectedFile) {
            setError(pdfOnly ? "Please select a PDF file first." : "Please select a PDF, DOCX, or PPTX file first.");
            return;
        }
        if (pdfOnly && !selectedFile.name.toLowerCase().endsWith(".pdf") && selectedFile.type !== "application/pdf") {
            setError("Please select a PDF file.");
            return;
        }
        setUploading(true);
        setError(null);
        try {
            const result = await documentService.upload(selectedFile, deduplicate);
            notify("Document uploaded & processed", {
                description: `${result.filename} (${result.page_count} page${result.page_count === 1 ? "" : "s"}) ready.`,
                tone: "success",
            });
            setSelectedFile(null);
            onUploaded(result);
            onClose();
        }
        catch (err) {
            setError(normalizeApiError(err).message);
        }
        finally {
            setUploading(false);
        }
    };
    return (<ModalDialog open={open} onClose={onClose} title={pdfOnly ? "Upload PDF" : "Upload Academic Document"} subtitle={pdfOnly ? "Add a PDF to your Learning AI document list." : "Supports digital or scanned PDF, DOCX, and PPTX course materials."}>
      <form onSubmit={handleSubmit} className="space-y-4">
        {error ? <ErrorBanner title="Upload failed" message={error}/> : null}

        <label htmlFor="doc-upload-file" className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-[var(--border-accent)] bg-[var(--bg-input)] p-6 text-center transition hover:bg-[var(--bg-card-elevated)] sm:p-8">
          <div className="flex h-11 w-11 items-center justify-center rounded-md bg-[var(--accent-tint)] text-[var(--accent-primary)]">
            <FileUp className="h-5 w-5" aria-hidden="true"/>
          </div>
          <div className="w-full min-w-0 max-w-full px-2">
            {selectedFile ? (<FilenameText filename={selectedFile.name} mode="wrap" className="text-center text-sm font-medium text-[var(--text-primary)]"/>) : (<span className="text-sm font-medium text-[var(--text-primary)]">
                {pdfOnly ? "Choose a PDF file" : "Choose a PDF, DOCX, or PPTX file"}
              </span>)}
          </div>
          <span className="text-xs text-[var(--text-muted)]">
            {selectedFile
            ? `${(selectedFile.size / 1024).toFixed(1)} KB`
            : "Preserves layout coordinates, tables, equations, and figures"}
          </span>
          <input id="doc-upload-file" name="file" type="file" accept={pdfOnly ? ".pdf,application/pdf" : ".pdf,.docx,.pptx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,application/vnd.openxmlformats-officedocument.presentationml.presentation"} className="visually-hidden" onChange={(e) => {
            const file = e.target.files?.[0] ?? null;
            setSelectedFile(file);
            setError(null);
        }}/>
        </label>

        <div className="flex items-center gap-2.5">
          <input id="doc-deduplicate" type="checkbox" checked={deduplicate} onChange={(e) => setDeduplicate(e.target.checked)} className="h-4 w-4 accent-[var(--accent-primary)]"/>
          <label htmlFor="doc-deduplicate" className="text-sm text-[var(--text-secondary)]">
            Reuse existing document if SHA-256 content already exists
          </label>
        </div>

        <div className="flex flex-col-reverse gap-2.5 pt-2 sm:flex-row sm:items-center sm:justify-end sm:gap-3">
          <button type="button" onClick={onClose} className="min-h-11 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-4 text-sm font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] sm:min-h-10">
            Cancel
          </button>
          <button type="submit" disabled={uploading} className="cobalt-cta min-h-11 inline-flex items-center justify-center gap-2 rounded-md px-5 text-sm font-semibold disabled:opacity-60 sm:min-h-10">
            <Upload className="h-4 w-4" aria-hidden="true"/>
            <span>{uploading ? "Processing..." : "Upload & Extract"}</span>
          </button>
        </div>
      </form>
    </ModalDialog>);
}
