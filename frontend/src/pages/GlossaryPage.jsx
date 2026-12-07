import React, { useCallback, useEffect, useState } from "react";
import { BookOpen, Download, Edit3, Plus, Search, Sparkles, Trash2, Upload } from "lucide-react";
import { normalizeApiError } from "../api/client";
import { documentService, glossaryService } from "../api/services";
import { EmptyState, LoadingState } from "../components/FeedbackPrimitives";
import { ModalDialog } from "../components/ModalDialog";
import { useAuth } from "../contexts/AuthContext";
import { useToast } from "../contexts/ToastContext";
export function GlossaryPage() {
    const { sessionRevision } = useAuth();
    const { notify, dismissByKey } = useToast();
    const [loading, setLoading] = useState(true);
    const [entries, setEntries] = useState([]);
    const [docs, setDocs] = useState([]);
    const [version, setVersion] = useState("0");
    const [searchQuery, setSearchQuery] = useState("");
    const [subjectFilter, setSubjectFilter] = useState("");
    const [modalOpen, setModalOpen] = useState(false);
    const [aiModalOpen, setAiModalOpen] = useState(false);
    const [aiDocId, setAiDocId] = useState("");
    const [aiTargetLang, setAiTargetLang] = useState("hi");
    const [aiGenerating, setAiGenerating] = useState(false);
    const [editingEntry, setEditingEntry] = useState(null);
    const [term, setTerm] = useState("");
    const [sourceLang, setSourceLang] = useState("en");
    const [targetLang, setTargetLang] = useState("hi");
    const [translatedTerm, setTranslatedTerm] = useState("");
    const [subject, setSubject] = useState("general");
    const [definition, setDefinition] = useState("");
    const [saving, setSaving] = useState(false);
    const loadGlossary = useCallback(async () => {
        setLoading(true);
        dismissByKey("glossary-error");
        try {
            const [res, docsRes] = await Promise.all([
                glossaryService.list({
                    query: searchQuery.trim() || undefined,
                    subject: subjectFilter.trim() || undefined,
                }),
                documentService.list(50, 0).catch(() => ({ documents: [] })),
            ]);
            setEntries(res.entries);
            setVersion(res.glossary_version);
            const docList = docsRes.documents || [];
            setDocs(docList);
            if (docList.length > 0) {
                setAiDocId((prev) => prev || docList[0].document_id);
            }
        }
        catch (err) {
            notify("Failed to load glossary", {
                description: normalizeApiError(err).message,
                tone: "error",
                dedupKey: "glossary-error",
                action: { label: "Retry", onClick: () => void loadGlossary() },
            });
        }
        finally {
            setLoading(false);
        }
    }, [dismissByKey, notify, searchQuery, subjectFilter]);
    useEffect(() => {
        void loadGlossary();
    }, [loadGlossary, sessionRevision]);
    const openCreateModal = () => {
        setEditingEntry(null);
        setTerm("");
        setSourceLang("en");
        setTargetLang("hi");
        setTranslatedTerm("");
        setSubject("general");
        setDefinition("");
        setModalOpen(true);
    };
    const openEditModal = (entry) => {
        setEditingEntry(entry);
        setTerm(entry.term);
        setSourceLang(entry.source_language);
        setTargetLang(entry.target_language);
        setTranslatedTerm(entry.translated_term);
        setSubject(entry.subject);
        setDefinition(entry.definition ?? "");
        setModalOpen(true);
    };
    const handleSave = async (e) => {
        e.preventDefault();
        setSaving(true);
        try {
            if (editingEntry) {
                await glossaryService.update(editingEntry.glossary_entry_id, {
                    translated_term: translatedTerm.trim(),
                    subject: subject.trim() || "general",
                    definition: definition.trim() || undefined,
                });
                notify("Glossary term updated", { tone: "success" });
            }
            else {
                await glossaryService.create({
                    term: term.trim(),
                    source_language: sourceLang.trim().toLowerCase(),
                    target_language: targetLang.trim().toLowerCase(),
                    translated_term: translatedTerm.trim(),
                    subject: subject.trim() || "general",
                    definition: definition.trim() || undefined,
                    conflict_policy: "overwrite",
                });
                notify("Glossary term added", { tone: "success" });
            }
            setModalOpen(false);
            await loadGlossary();
        }
        catch (err) {
            notify("Save failed", { description: normalizeApiError(err).message, tone: "error" });
        }
        finally {
            setSaving(false);
        }
    };
    const handleDelete = async (entry) => {
        try {
            await glossaryService.remove(entry.glossary_entry_id);
            notify("Glossary entry removed", { description: entry.term, tone: "success" });
            await loadGlossary();
        }
        catch (err) {
            notify("Delete failed", { description: normalizeApiError(err).message, tone: "error" });
        }
    };
    const handleExportJson = async () => {
        try {
            const payload = await glossaryService.exportEntries();
            const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `matlp-glossary-v${payload.glossary_version}.json`;
            a.click();
            URL.revokeObjectURL(url);
            notify("Glossary exported", { tone: "success" });
        }
        catch (err) {
            notify("Export failed", { description: normalizeApiError(err).message, tone: "error" });
        }
    };
    const handleImportJson = async (e) => {
        const file = e.target.files?.[0];
        if (!file)
            return;
        try {
            const parsed = JSON.parse(await file.text());
            if (!Array.isArray(parsed.entries) || parsed.entries.length === 0) {
                throw new Error("JSON must include a non-empty `entries` array.");
            }
            const res = await glossaryService.importEntries(parsed.entries.map((item) => ({
                term: item.term,
                source_language: item.source_language || "en",
                target_language: item.target_language || "hi",
                translated_term: item.translated_term || item.preferred_translation,
                subject: item.subject || "general",
                definition: item.definition,
            })));
            notify("Glossary imported", {
                description: `Created ${res.created}, updated ${res.updated}, skipped ${res.skipped}.`,
                tone: "success",
            });
            await loadGlossary();
        }
        catch (err) {
            notify("Import failed", {
                description: err instanceof Error ? err.message : "Invalid glossary JSON",
                tone: "error",
            });
        }
        finally {
            e.target.value = "";
        }
    };
    if (loading && entries.length === 0)
        return <LoadingState label="Loading academic glossary..."/>;
    return (<div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="font-editorial text-2xl font-semibold text-[var(--text-primary)] sm:text-3xl">
            Academic Glossary
          </h1>
          <p className="text-xs text-[var(--text-secondary)]">
            Consistent domain terminology enforced during translation and RAG · Version {version}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="min-h-10 inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3.5 text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
            <Upload className="h-3.5 w-3.5" aria-hidden="true"/>
            <span>Import JSON</span>
            <input type="file" accept=".json" className="visually-hidden" onChange={handleImportJson}/>
          </label>
          <button type="button" onClick={handleExportJson} className="min-h-10 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3.5 text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
            <Download className="h-3.5 w-3.5" aria-hidden="true"/>
            <span>Export JSON</span>
          </button>
          <button type="button" onClick={() => setAiModalOpen(true)} disabled={docs.length === 0} className="min-h-10 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-accent)] bg-[var(--bg-card)] px-3.5 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-card-elevated)] disabled:opacity-50">
            <Sparkles className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true"/>
            <span>AI Generate Terms</span>
          </button>
          <button type="button" onClick={openCreateModal} className="cobalt-cta min-h-10 inline-flex items-center gap-1.5 rounded-md px-4 text-xs font-semibold">
            <Plus className="h-4 w-4" aria-hidden="true"/>
            <span>Add Term</span>
          </button>
        </div>
      </div>

      {/* Filter Bar */}
      <form role="search" onSubmit={(e) => e.preventDefault()} className="obsidian-card flex flex-wrap items-center gap-3 p-3.5">
        <div className="relative w-full flex-1 sm:w-auto sm:min-w-52">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" aria-hidden="true"/>
          <label htmlFor="glossary-search" className="visually-hidden">
            Search glossary terms
          </label>
          <input id="glossary-search" type="search" value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)} placeholder="Search term or translation..." className="min-h-9 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] pl-9 pr-3 text-xs text-[var(--text-primary)]"/>
        </div>
        <label htmlFor="glossary-subject" className="visually-hidden">
          Filter by subject
        </label>
        <input id="glossary-subject" value={subjectFilter} onChange={(e) => setSubjectFilter(e.target.value)} placeholder="Subject filter (e.g. cs)" className="min-h-9 w-44 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
      </form>

      {entries.length === 0 ? (<EmptyState icon={<BookOpen className="h-6 w-6" aria-hidden="true"/>} title="No glossary entries found" description="Add technical course terms and preferred regional translations so Granite preserves domain accuracy." action={<button type="button" onClick={openCreateModal} className="cobalt-cta min-h-10 inline-flex items-center gap-1.5 rounded-md px-4 text-xs font-semibold">
              <Plus className="h-4 w-4" aria-hidden="true"/>
              <span>Create First Term</span>
            </button>}/>) : (<div className="obsidian-card overflow-x-auto p-5">
          <table className="w-full text-left text-xs">
            <caption className="visually-hidden">Academic glossary terms</caption>
            <thead>
              <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                <th scope="col" className="pb-2.5 font-medium">Term</th>
                <th scope="col" className="pb-2.5 font-medium">Languages</th>
                <th scope="col" className="pb-2.5 font-medium">Translated Term</th>
                <th scope="col" className="pb-2.5 font-medium">Subject</th>
                <th scope="col" className="pb-2.5 text-right font-medium">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {entries.map((entry) => (<tr key={entry.glossary_entry_id}>
                  <td className="py-3 font-semibold text-[var(--text-primary)]">
                    {entry.term}
                    {entry.definition ? (<p className="mt-0.5 text-[11px] font-normal text-[var(--text-muted)]">
                        {entry.definition}
                      </p>) : null}
                  </td>
                  <td className="py-3 uppercase text-[var(--text-secondary)]">
                    {entry.source_language} → {entry.target_language}
                  </td>
                  <td className="py-3 font-medium text-[var(--status-success)]">
                    {entry.translated_term}
                  </td>
                  <td className="py-3 text-[var(--text-secondary)]">{entry.subject}</td>
                  <td className="py-3 text-right">
                    <div className="inline-flex gap-1.5">
                      <button type="button" onClick={() => openEditModal(entry)} aria-label={`Edit ${entry.term}`} className="rounded-md p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-card-elevated)] hover:text-[var(--text-primary)]">
                        <Edit3 className="h-3.5 w-3.5" aria-hidden="true"/>
                      </button>
                      <button type="button" onClick={() => handleDelete(entry)} aria-label={`Delete ${entry.term}`} className="rounded-md p-1.5 text-[var(--text-muted)] hover:bg-[var(--status-danger-bg)] hover:text-[var(--status-danger)]">
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true"/>
                      </button>
                    </div>
                  </td>
                </tr>))}
            </tbody>
          </table>
        </div>)}

      <ModalDialog open={modalOpen} onClose={() => setModalOpen(false)} title={editingEntry ? "Edit Glossary Term" : "Add Glossary Term"}>
        <form onSubmit={handleSave} className="space-y-3.5">
          <div>
            <label htmlFor="gl-term" className="mb-1 block text-xs text-[var(--text-secondary)]">
              Source Term
            </label>
            <input id="gl-term" required disabled={Boolean(editingEntry)} value={term} onChange={(e) => setTerm(e.target.value)} placeholder="Attention Mechanism" className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)] disabled:opacity-60"/>
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="gl-src" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Source Language
              </label>
              <input id="gl-src" required disabled={Boolean(editingEntry)} value={sourceLang} onChange={(e) => setSourceLang(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)] disabled:opacity-60"/>
            </div>
            <div>
              <label htmlFor="gl-tgt" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Target Language
              </label>
              <input id="gl-tgt" required disabled={Boolean(editingEntry)} value={targetLang} onChange={(e) => setTargetLang(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)] disabled:opacity-60"/>
            </div>
          </div>
          <div>
            <label htmlFor="gl-trans" className="mb-1 block text-xs text-[var(--text-secondary)]">
              Preferred Translation
            </label>
            <input id="gl-trans" required value={translatedTerm} onChange={(e) => setTranslatedTerm(e.target.value)} placeholder="ध्यान तंत्र" className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="gl-subj" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Subject Domain
              </label>
              <input id="gl-subj" value={subject} onChange={(e) => setSubject(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
            </div>
            <div>
              <label htmlFor="gl-def" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Definition (optional)
              </label>
              <input id="gl-def" value={definition} onChange={(e) => setDefinition(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
            </div>
          </div>
          <div className="flex justify-end gap-2.5 pt-2">
            <button type="button" onClick={() => setModalOpen(false)} className="min-h-9 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-4 text-xs font-semibold text-[var(--text-secondary)]">
              Cancel
            </button>
            <button type="submit" disabled={saving} className="cobalt-cta min-h-9 rounded-md px-4 text-xs font-semibold disabled:opacity-60">
              {saving ? "Saving..." : "Save Term"}
            </button>
          </div>
        </form>
      </ModalDialog>

      <ModalDialog open={aiModalOpen} onClose={() => setAiModalOpen(false)} title="AI Glossary & Subject Extraction">
        <form onSubmit={async (e) => {
            e.preventDefault();
            if (!aiDocId)
                return;
            setAiGenerating(true);
            try {
                const res = await glossaryService.generateFromDocument(aiDocId, {
                    source_language: "en",
                    target_language: aiTargetLang,
                    max_terms: 6,
                    save_to_glossary: true,
                });
                setAiModalOpen(false);
                await loadGlossary();
                if (res.fallback_triggered) {
                    notify("IBM Granite quota exhausted. Switching to Groq.", {
                        description: `Extracted ${res.saved_count} terms (${res.subject_identified}) via Groq (${res.model_id}).`,
                        tone: "warning",
                        dedupKey: "glossary-fallback",
                    });
                }
                else {
                    notify(`Extracted ${res.saved_count} glossary terms`, {
                        description: `Subject: ${res.subject_identified} · Generated using IBM Granite.`,
                        tone: "success",
                    });
                }
            }
            catch (err) {
                notify("AI glossary generation failed", {
                    description: normalizeApiError(err).message,
                    tone: "error",
                    dedupKey: "glossary-error",
                });
            }
            finally {
                setAiGenerating(false);
            }
        }} className="space-y-3.5">
          <div>
            <label htmlFor="ai-gl-doc" className="mb-1 block text-xs text-[var(--text-secondary)]">
              Source Document
            </label>
            <select id="ai-gl-doc" value={aiDocId} onChange={(e) => setAiDocId(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
              {docs.map((d) => (<option key={d.document_id} value={d.document_id}>
                  {d.title || d.filename}
                </option>))}
            </select>
          </div>
          <div>
            <label htmlFor="ai-gl-lang" className="mb-1 block text-xs text-[var(--text-secondary)]">
              Target Language Code
            </label>
            <input id="ai-gl-lang" value={aiTargetLang} onChange={(e) => setAiTargetLang(e.target.value)} placeholder="hi" className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
          </div>
          <div className="flex justify-end gap-2.5 pt-2">
            <button type="button" onClick={() => setAiModalOpen(false)} className="min-h-9 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-4 text-xs font-semibold text-[var(--text-secondary)]">
              Cancel
            </button>
            <button type="submit" disabled={aiGenerating || !aiDocId} className="cobalt-cta min-h-9 rounded-md px-4 text-xs font-semibold disabled:opacity-60">
              {aiGenerating ? "Extracting..." : "Extract & Save Terms"}
            </button>
          </div>
        </form>
      </ModalDialog>
    </div>);
}
