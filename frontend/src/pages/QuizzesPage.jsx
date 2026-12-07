import React, { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { CheckCircle2, ExternalLink, HelpCircle, Play, Send, XCircle } from "lucide-react";
import { normalizeApiError } from "../api/client";
import { documentService, learningService, ragService, translationService } from "../api/services";
import { EmptyState, LoadingState } from "../components/FeedbackPrimitives";
import { useAuth } from "../contexts/AuthContext";
import { useToast } from "../contexts/ToastContext";
import { formatQuizProviderLabel, getQuizFallbackNotice } from "../utils/translationProvider";
export function QuizzesPage() {
    const { sessionRevision } = useAuth();
    const { notify, dismissByKey } = useToast();
    const [loading, setLoading] = useState(true);
    const [docs, setDocs] = useState([]);
    const [languages, setLanguages] = useState([]);
    const [selectedDocId, setSelectedDocId] = useState("");
    const [numQuestions, setNumQuestions] = useState(3);
    const [difficulty, setDifficulty] = useState("mixed");
    const [questionTypes, setQuestionTypes] = useState(["mcq", "short_answer"]);
    const [answerLang, setAnswerLang] = useState("en");
    const [topic, setTopic] = useState("");
    const [savedQuizzes, setSavedQuizzes] = useState([]);
    const [activeQuiz, setActiveQuiz] = useState(null);
    const [answers, setAnswers] = useState({});
    const [latestAttempt, setLatestAttempt] = useState(null);
    const [pastAttempts, setPastAttempts] = useState([]);
    const [generating, setGenerating] = useState(false);
    const [submitting, setSubmitting] = useState(false);
    const [quizProviderStatus, setQuizProviderStatus] = useState(null);
    const loadWorkspace = useCallback(async () => {
        setLoading(true);
        dismissByKey("quiz-error");
        try {
            const [docsRes, langsRes, statusRes] = await Promise.all([
                documentService.list(50, 0),
                translationService.languages(),
                typeof learningService.quizProviderStatus === "function"
                    ? learningService.quizProviderStatus().catch(() => null)
                    : Promise.resolve(null),
            ]);
            setDocs(docsRes.documents);
            setLanguages(langsRes.languages);
            if (statusRes) {
                setQuizProviderStatus(statusRes);
            }
            if (docsRes.documents.length > 0) {
                setSelectedDocId((current) => current || docsRes.documents[0].document_id);
            }
        }
        catch (err) {
            notify("Failed to load quiz workspace", {
                description: normalizeApiError(err).message,
                tone: "error",
                dedupKey: "quiz-error",
                action: { label: "Retry", onClick: () => void loadWorkspace() },
            });
        }
        finally {
            setLoading(false);
        }
    }, [dismissByKey, notify]);
    useEffect(() => {
        void loadWorkspace();
    }, [loadWorkspace, sessionRevision]);
    const loadQuizzesForDoc = useCallback(async (docId) => {
        if (!docId)
            return;
        try {
            const res = await learningService.listQuizzes(docId);
            setSavedQuizzes(res.quizzes);
            if (res.quizzes.length > 0) {
                const first = res.quizzes[0];
                setActiveQuiz(first);
                setAnswers({});
                setLatestAttempt(null);
                const attempts = await learningService.listQuizAttempts(docId, first.quiz_id).catch(() => []);
                setPastAttempts(attempts);
            }
            else {
                setActiveQuiz(null);
                setPastAttempts([]);
            }
        }
        catch {
            setSavedQuizzes([]);
        }
    }, []);
    useEffect(() => {
        if (selectedDocId) {
            void loadQuizzesForDoc(selectedDocId);
        }
    }, [selectedDocId, loadQuizzesForDoc]);
    useEffect(() => {
        if (activeQuiz && (activeQuiz.fallback_triggered || quizProviderStatus?.granite_quota_exhausted)) {
            notify(getQuizFallbackNotice(activeQuiz) || "IBM quota exhausted. Automatically switched to Groq.", {
                description: activeQuiz.questions?.length
                    ? `${activeQuiz.questions.length} grounded question(s) generated via Groq.`
                    : undefined,
                tone: "warning",
                dedupKey: "quiz-fallback-notice",
                testId: "quiz-fallback-banner",
                dismissLabel: "Dismiss quiz fallback notice",
            });
        }
        else {
            dismissByKey("quiz-fallback-notice");
        }
    }, [activeQuiz, quizProviderStatus, notify, dismissByKey]);
    useEffect(() => {
        if (activeQuiz?.insufficient_evidence && activeQuiz?.sufficiency_note) {
            notify("Limited document evidence", {
                description: activeQuiz.sufficiency_note,
                tone: "info",
                dedupKey: "quiz-sufficiency-notice",
                dismissLabel: "Dismiss evidence notice",
            });
        }
        else {
            dismissByKey("quiz-sufficiency-notice");
        }
    }, [activeQuiz, notify, dismissByKey]);
    const handleGenerate = async (e) => {
        e.preventDefault();
        if (!selectedDocId)
            return;
        setGenerating(true);
        dismissByKey("quiz-error");
        try {
            await ragService.index(selectedDocId, "en").catch(() => null);
            const quiz = await learningService.generateQuiz(selectedDocId, {
                topic: topic.trim() || undefined,
                num_questions: numQuestions,
                difficulty,
                question_types: questionTypes.length > 0 ? questionTypes : ["mcq", "short_answer"],
                answer_language: answerLang,
            });
            setActiveQuiz(quiz);
            setAnswers({});
            setLatestAttempt(null);
            setPastAttempts([]);
            await loadQuizzesForDoc(selectedDocId);
            if (quiz.fallback_triggered) {
                notify(getQuizFallbackNotice(quiz) || "IBM quota exhausted. Automatically switched to Groq.", {
                    description: `${quiz.questions.length} grounded question(s) generated via Groq.`,
                    tone: "warning",
                    dedupKey: "quiz-fallback-notice",
                    testId: "quiz-fallback-banner",
                    dismissLabel: "Dismiss quiz fallback notice",
                });
            }
            else {
                notify("Practice quiz generated", {
                    description: `${quiz.questions.length} grounded question(s) ready.`,
                    tone: "success",
                    dedupKey: "quiz-generated-ok",
                });
            }
        }
        catch (err) {
            const msg = normalizeApiError(err).message;
            notify("Quiz generation failed", { description: msg, tone: "error", dedupKey: "quiz-error" });
        }
        finally {
            setGenerating(false);
        }
    };
    const handleSubmit = async (e) => {
        e.preventDefault();
        if (!selectedDocId || !activeQuiz)
            return;
        setSubmitting(true);
        try {
            const attempt = await learningService.submitQuiz(selectedDocId, activeQuiz.quiz_id, answers);
            setLatestAttempt(attempt);
            const attempts = await learningService.listQuizAttempts(selectedDocId, activeQuiz.quiz_id);
            setPastAttempts(attempts);
            notify(`Scored ${attempt.score}/${attempt.total} (${attempt.percentage}%)`, {
                tone: "success",
            });
        }
        catch (err) {
            notify("Quiz submission failed", { description: normalizeApiError(err).message, tone: "error" });
        }
        finally {
            setSubmitting(false);
        }
    };
    if (loading)
        return <LoadingState label="Loading quiz interface..."/>;
    return (<div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="font-editorial text-2xl font-semibold text-[var(--text-primary)] sm:text-3xl">
            Grounded Practice Quizzes
          </h1>
          <p className="text-xs text-[var(--text-secondary)]">
            Generate MCQ and short-answer assessments verified against document chunks
          </p>
        </div>
      </div>

      {docs.length === 0 ? (<EmptyState icon={<HelpCircle className="h-6 w-6" aria-hidden="true"/>} title="No documents available for quizzes" description="Upload an academic PDF, DOCX, or PPTX document to generate practice questions."/>) : (<div className="grid gap-5 xl:grid-cols-12">
          {/* Generator + Saved Quizzes List */}
          <aside className="space-y-4 xl:col-span-4">
            <form onSubmit={handleGenerate} className="obsidian-card space-y-3.5 p-5">
              <h2 className="text-base font-semibold text-[var(--text-primary)]">Generate Quiz</h2>
              <div>
                <label htmlFor="quiz-doc" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  Source Document
                </label>
                <select id="quiz-doc" value={selectedDocId} onChange={(e) => setSelectedDocId(e.target.value)} className="min-h-10 w-full min-w-0 max-w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                  {docs.map((d) => (<option key={d.document_id} value={d.document_id}>
                      {d.title || d.filename}
                    </option>))}
                </select>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label htmlFor="quiz-count" className="mb-1 block text-xs text-[var(--text-secondary)]">
                    Questions
                  </label>
                  <input id="quiz-count" type="number" min={1} max={10} value={numQuestions} onChange={(e) => setNumQuestions(Number(e.target.value))} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
                </div>
                <div>
                  <label htmlFor="quiz-lang" className="mb-1 block text-xs text-[var(--text-secondary)]">
                    Language
                  </label>
                  <select id="quiz-lang" value={answerLang} onChange={(e) => setAnswerLang(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                    {languages.map((l) => (<option key={l.code} value={l.code}>
                        {l.name}
                      </option>))}
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label htmlFor="quiz-difficulty" className="mb-1 block text-xs text-[var(--text-secondary)]">
                    Difficulty
                  </label>
                  <select id="quiz-difficulty" value={difficulty} onChange={(e) => setDifficulty(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                    <option value="mixed">Mixed</option>
                    <option value="easy">Easy</option>
                    <option value="medium">Medium</option>
                    <option value="hard">Hard</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="quiz-topic" className="mb-1 block text-xs text-[var(--text-secondary)]">
                    Topic Focus (optional)
                  </label>
                  <input id="quiz-topic" value={topic} onChange={(e) => setTopic(e.target.value)} placeholder="e.g. Attention or thermo" className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
                </div>
              </div>

              <div className="flex flex-wrap gap-2 text-[11px] text-[var(--text-secondary)]">
                {[
                  { id: "mcq", label: "MCQ" },
                  { id: "multiple_correct", label: "Multi-Correct" },
                  { id: "true_false", label: "True/False" },
                  { id: "short_answer", label: "Short Answer" },
                ].map((qt) => {
                    const checked = questionTypes.includes(qt.id);
                    return (<label key={qt.id} className="inline-flex cursor-pointer items-center gap-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-1">
                        <input type="checkbox" checked={checked} onChange={() => setQuestionTypes((prev) => (prev.includes(qt.id) ? prev.filter((x) => x !== qt.id) : [...prev, qt.id]))} className="accent-[var(--accent-primary)]"/>
                        <span>{qt.label}</span>
                      </label>);
                })}
              </div>

              <button type="submit" disabled={generating} className="cobalt-cta min-h-10 inline-flex w-full items-center justify-center gap-2 rounded-md text-xs font-semibold disabled:opacity-60">
                <Play className="h-3.5 w-3.5" aria-hidden="true"/>
                <span>{generating ? "Generating..." : "Generate Quiz"}</span>
              </button>
            </form>

            <div className="obsidian-card space-y-2.5 p-5">
              <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                Saved Quizzes ({savedQuizzes.length})
              </h3>
              {savedQuizzes.length === 0 ? (<p className="text-xs text-[var(--text-muted)]">No quizzes generated yet.</p>) : (<ul className="matlp-scroll max-h-72 space-y-2 overflow-y-auto pr-1">
                  {savedQuizzes.map((q) => (<li key={q.quiz_id}>
                      <button type="button" onClick={async () => {
                        setActiveQuiz(q);
                        setAnswers({});
                        setLatestAttempt(null);
                        const attempts = await learningService
                            .listQuizAttempts(selectedDocId, q.quiz_id)
                            .catch(() => []);
                        setPastAttempts(attempts);
                    }} className={`w-full rounded-md p-3 text-left text-xs transition ${activeQuiz?.quiz_id === q.quiz_id
                        ? "obsidian-card-active"
                        : "border border-[var(--border-subtle)] bg-[var(--bg-input)] hover:border-[var(--border-strong)]"}`}>
                        <p className="font-semibold text-[var(--text-primary)]">
                          {q.questions.length} Questions · {q.answer_language.toUpperCase()}
                        </p>
                        {formatQuizProviderLabel(q) ? (<p className="mt-0.5 text-[11px] font-medium text-[var(--accent-primary)]">
                            {formatQuizProviderLabel(q)}
                          </p>) : null}
                        <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                          {new Date(q.created_at).toLocaleString()}
                        </p>
                      </button>
                    </li>))}
                </ul>)}
            </div>
          </aside>

          {/* Quiz Runner + Feedback */}
          <section className="obsidian-card space-y-5 p-5 xl:col-span-8">
            {!activeQuiz ? (<div className="flex min-h-72 flex-col items-center justify-center text-center">
                <HelpCircle className="h-8 w-8 text-[var(--accent-primary)]" aria-hidden="true"/>
                <h2 className="mt-3 text-base font-semibold text-[var(--text-primary)]">
                  Select or generate a quiz
                </h2>
                <p className="mt-1 max-w-md text-xs text-[var(--text-secondary)]">
                  Questions are automatically grounded in your indexed course sections with instant
                  grading and rationales.
                </p>
              </div>) : (<>
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-3">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="text-base font-bold text-[var(--text-primary)]">
                        Quiz #{activeQuiz.quiz_id}
                      </h2>
                      {formatQuizProviderLabel(activeQuiz) ? (<span data-testid="quiz-provider-badge" className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--text-secondary)]">
                          {formatQuizProviderLabel(activeQuiz)}
                        </span>) : null}
                    </div>
                    <p className="text-xs text-[var(--text-muted)]">
                      {activeQuiz.questions.length} question(s) · Attempts recorded:{" "}
                      {pastAttempts.length}
                      {activeQuiz.model_id ? ` · Model: ${activeQuiz.model_id}` : ""}
                    </p>
                  </div>
                  {latestAttempt ? (<span className="tabular-nums rounded-md bg-[var(--status-success-bg)] px-3 py-1.5 text-sm font-bold text-[var(--status-success)]">
                      Score: {latestAttempt.score}/{latestAttempt.total} ({latestAttempt.percentage}%)
                    </span>) : null}
                </div>

                <form onSubmit={handleSubmit} className="space-y-4">
                  {activeQuiz.questions.map((q, idx) => {
                    const feedback = latestAttempt?.feedback.find((f) => f.question_id === q.question_id);
                    return (<fieldset key={q.question_id} className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-4 space-y-3">
                        <legend className="px-1 text-sm font-semibold text-[var(--text-primary)]">
                          Q{idx + 1}. {q.question_text || q.prompt}
                        </legend>
                        <div className="flex flex-wrap items-center gap-2 text-[11px] text-[var(--text-muted)]">
                          <span className="rounded bg-[var(--bg-card)] px-2 py-0.5 uppercase">{q.question_type.replaceAll("_", " ")}</span>
                          {q.difficulty ? (<span className="rounded bg-[var(--bg-card)] px-2 py-0.5 capitalize">{q.difficulty}</span>) : null}
                          {q.source_page ? (<span>Page {q.source_page}{q.source_section ? ` · ${q.source_section}` : ""}</span>) : null}
                        </div>

                        {q.question_type === "multiple_correct" && q.options.length > 0 ? (<div className="space-y-2">
                            {q.options.map((opt) => {
                                const selectedList = String(answers[q.question_id] || "")
                                    .split(",")
                                    .map((s) => s.trim())
                                    .filter(Boolean);
                                const isChecked = selectedList.includes(opt);
                                return (<label key={opt} className="flex cursor-pointer items-center gap-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 py-2 text-xs text-[var(--text-primary)] hover:border-[var(--border-accent)]">
                                    <input type="checkbox" checked={isChecked} onChange={() => {
                                        const next = isChecked ? selectedList.filter((s) => s !== opt) : [...selectedList, opt];
                                        setAnswers((prev) => ({ ...prev, [q.question_id]: next.join(", ") }));
                                    }} className="accent-[var(--accent-primary)]"/>
                                    <span>{opt}</span>
                                  </label>);
                            })}
                          </div>) : (q.question_type === "mcq" || q.question_type === "true_false") && q.options.length > 0 ? (<div className="space-y-2">
                            {q.options.map((opt) => (<label key={opt} className="flex cursor-pointer items-center gap-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 py-2 text-xs text-[var(--text-primary)] hover:border-[var(--border-accent)]">
                                <input type="radio" name={q.question_id} value={opt} checked={answers[q.question_id] === opt} onChange={() => setAnswers((prev) => ({ ...prev, [q.question_id]: opt }))} className="accent-[var(--accent-primary)]"/>
                                <span>{opt}</span>
                              </label>))}
                          </div>) : (<div>
                            <label htmlFor={`ans-${q.question_id}`} className="visually-hidden">
                              Your answer for question {idx + 1}
                            </label>
                            <textarea id={`ans-${q.question_id}`} rows={2} value={answers[q.question_id] ?? ""} onChange={(e) => setAnswers((prev) => ({
                                ...prev,
                                [q.question_id]: e.target.value,
                            }))} placeholder="Type your concise academic answer..." className="w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2.5 text-xs text-[var(--text-primary)]"/>
                          </div>)}

                        {feedback ? (<div className={`rounded-md p-3 text-xs ${feedback.is_correct
                                ? "bg-[var(--status-success-bg)] text-[var(--status-success)]"
                                : "bg-[var(--status-danger-bg)] text-[var(--status-danger)]"}`}>
                            <div className="flex items-center gap-1.5 font-semibold">
                              {feedback.is_correct ? (<CheckCircle2 className="h-4 w-4" aria-hidden="true"/>) : (<XCircle className="h-4 w-4" aria-hidden="true"/>)}
                              <span>
                                {feedback.is_correct ? "Correct" : `Expected: ${feedback.correct_answer}`}
                              </span>
                            </div>
                            <p className="mt-1 text-[var(--text-secondary)]">{feedback.explanation}</p>
                            {feedback.citations.length > 0 ? (<div className="mt-2 flex flex-wrap gap-1.5">
                                {feedback.citations.map((cit) => (<Link key={cit.citation_id} to={`/documents/${cit.document_id}?page=${cit.page_number}&block=${cit.block_id}`} className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-0.5 text-[11px] text-[var(--text-primary)] hover:border-[var(--border-accent)]">
                                    <span>
                                      Page {cit.page_number} · {cit.block_id}
                                    </span>
                                    <ExternalLink className="h-3 w-3" aria-hidden="true"/>
                                  </Link>))}
                              </div>) : null}
                          </div>) : null}
                      </fieldset>);
                })}

                  <div className="flex justify-end">
                    <button type="submit" disabled={submitting || Object.keys(answers).length === 0} className="cobalt-cta min-h-10 inline-flex items-center gap-2 rounded-md px-5 text-xs font-semibold disabled:opacity-50">
                      <Send className="h-3.5 w-3.5" aria-hidden="true"/>
                      <span>{submitting ? "Grading..." : "Submit Quiz Answers"}</span>
                    </button>
                  </div>
                </form>
              </>)}
          </section>
        </div>)}
    </div>);
}
