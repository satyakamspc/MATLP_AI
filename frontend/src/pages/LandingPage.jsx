import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, BookOpen, Download, FileText, HelpCircle, Languages, Menu, Mic, Moon, ShieldCheck, Sparkles, Sun, X, } from "lucide-react";
import { useAuth } from "../contexts/AuthContext";
const CAPABILITIES = [
    {
        icon: FileText,
        title: "Structured Extraction",
        desc: "Ingests PDFs, DOCX, and PPTX decks page-by-page while preserving reading order and figures.",
        to: "/documents",
    },
    {
        icon: ShieldCheck,
        title: "Privacy & PII Protection",
        desc: "Reversible Fernet pseudonymization inspects sensitive entities while preserving academic names.",
        to: "/privacy",
    },
    {
        icon: Languages,
        title: "Page-Wise Translation",
        desc: "Groups translated prose per source page using IBM Granite across 22+ languages with glossary lock.",
        to: "/translations",
    },
    {
        icon: Sparkles,
        title: "Citation-Grounded AI",
        desc: "Ask study questions with clickable source citations pinned directly to exact document pages.",
        to: "/assistant",
    },
    {
        icon: BookOpen,
        title: "Academic Glossary",
        desc: "Enforce consistent domain terminology across translations, explanations, and assessments.",
        to: "/glossary",
    },
    {
        icon: HelpCircle,
        title: "Practice Quizzes",
        desc: "Generate multilingual comprehension quizzes grounded directly in uploaded course material.",
        to: "/quizzes",
    },
    {
        icon: Mic,
        title: "Voice Studio",
        desc: "Spoken question transcription and audio playback across supported regional academic scripts.",
        to: "/voice",
    },
    {
        icon: Download,
        title: "Document Export",
        desc: "Reconstruct translated academic handouts and slide decks into print-ready PDF, DOCX, and PPTX.",
        to: "/exports",
    },
];
const WORKFLOW_STEPS = [
    { step: "01", title: "Parse & Index", desc: "Page-preserving extraction for PDF, DOCX & PPTX." },
    { step: "02", title: "Privacy Audit", desc: "Inspect PII while retaining academic citations." },
    { step: "03", title: "Translate Pages", desc: "Glossary-locked output grouped per page." },
    { step: "04", title: "Study & Export", desc: "RAG-cited Q&A, quizzes, and print-ready files." },
];
const OVERVIEW_ANCHORS = [
    { id: "overview-hero", label: "Overview" },
    { id: "overview-workflow", label: "Workflow Architecture" },
    { id: "overview-studios", label: "Workspace Studios" },
];
export function LandingPage() {
    const { isAuthenticated, colorScheme, setColorScheme } = useAuth();
    const [drawerOpen, setDrawerOpen] = useState(false);
    const ctaDestination = isAuthenticated ? "/documents" : "/login";
    const ctaLabel = isAuthenticated ? "Open Workspace" : "Sign in";
    useEffect(() => {
        if (!drawerOpen)
            return;
        const handleKey = (e) => {
            if (e.key === "Escape")
                setDrawerOpen(false);
        };
        window.addEventListener("keydown", handleKey);
        return () => window.removeEventListener("keydown", handleKey);
    }, [drawerOpen]);
    const scrollToSection = (id) => {
        setDrawerOpen(false);
        document.getElementById(id)?.scrollIntoView({ behavior: "smooth" });
    };
    return (<div className="paper-shell min-h-screen bg-[var(--bg-viewport)] text-[var(--text-primary)]">
      <a href="#overview-hero" className="skip-link">
        Skip to content
      </a>

      {/* Compact Sticky Top Bar with Hamburger Drawer Trigger */}
      <header className="sticky top-0 z-50 border-b border-[var(--border-subtle)] bg-[var(--bg-card)]">
        <div className="mx-auto flex h-14 max-w-[1380px] items-center justify-between gap-3 px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <button type="button" onClick={() => setDrawerOpen((prev) => !prev)} aria-label={drawerOpen ? "Close navigation menu" : "Open navigation menu"} aria-expanded={drawerOpen} aria-controls="landing-nav-drawer" className="inline-flex min-h-11 min-w-11 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-card-elevated)] lg:min-h-10 lg:min-w-10">
              {drawerOpen ? (<X className="h-5 w-5" aria-hidden="true"/>) : (<Menu className="h-5 w-5" aria-hidden="true"/>)}
            </button>

            <Link to="/" className="flex items-center gap-2">
              <span className="inline-flex h-7 w-7 items-center justify-center rounded-md bg-[var(--accent-primary)] text-[var(--cta-text)]">
                <Languages className="h-4 w-4" aria-hidden="true"/>
              </span>
              <span className="font-editorial text-lg font-semibold text-[var(--text-primary)]">
                MATLP_AI
              </span>
            </Link>
          </div>

          <div className="flex items-center gap-2 sm:gap-3">
            <div role="group" aria-label="Color theme" className="inline-flex items-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-0.5">
              <button type="button" onClick={() => setColorScheme("light")} aria-pressed={colorScheme === "light"} aria-label="Use light theme" className={`inline-flex h-9 w-9 items-center justify-center rounded-sm transition-colors ${colorScheme === "light"
            ? "bg-[var(--pill-active-bg)] text-[var(--pill-active-text)]"
            : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"}`}>
                <Sun className="h-4 w-4" aria-hidden="true"/>
              </button>
              <button type="button" onClick={() => setColorScheme("dark")} aria-pressed={colorScheme === "dark"} aria-label="Use dark theme" className={`inline-flex h-9 w-9 items-center justify-center rounded-sm transition-colors ${colorScheme === "dark"
            ? "bg-[var(--pill-active-bg)] text-[var(--pill-active-text)]"
            : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"}`}>
                <Moon className="h-4 w-4" aria-hidden="true"/>
              </button>
            </div>

            <Link to={ctaDestination} className="cobalt-cta inline-flex min-h-10 items-center gap-2 rounded-md px-4 text-xs font-semibold sm:text-sm">
              <span>{ctaLabel}</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true"/>
            </Link>
          </div>
        </div>
      </header>

      {/* Slide-out Navigation Drawer */}
      {drawerOpen ? (<div className="fixed inset-x-0 top-14 bottom-0 z-40 flex">
          <div className="fixed inset-x-0 top-14 bottom-0 bg-[#121413]/45" onClick={() => setDrawerOpen(false)} aria-hidden="true"/>
          <aside id="landing-nav-drawer" aria-label="Site navigation" className="matlp-drawer-panel relative z-10 flex h-full w-72 max-w-[85vw] flex-col justify-between border-r border-[var(--border-subtle)] bg-[var(--bg-card)] p-4">
            <div>
              <p className="px-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Platform Sections
              </p>
              <ul className="mt-2 space-y-1">
                {OVERVIEW_ANCHORS.map((item) => (<li key={item.id}>
                    <button type="button" onClick={() => scrollToSection(item.id)} className="flex min-h-11 w-full items-center rounded-md px-3 text-left text-sm font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-card-elevated)]">
                      {item.label}
                    </button>
                  </li>))}
              </ul>
            </div>

            <div className="space-y-2 border-t border-[var(--border-subtle)] pt-4">
              <Link to="/login" onClick={() => setDrawerOpen(false)} className="cobalt-cta flex min-h-11 w-full items-center justify-center rounded-md text-sm font-semibold">
                Sign in to Workspace
              </Link>
              <Link to="/register" onClick={() => setDrawerOpen(false)} className="flex min-h-11 w-full items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] text-sm font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-card-elevated)]">
                Create Account
              </Link>
            </div>
          </aside>
        </div>) : null}

      {/* Laptop Above-the-Fold Main Grid (natural vertical spacing preserved < lg) */}
      <main className="mx-auto max-w-[1380px] space-y-8 px-4 py-6 sm:px-6 lg:space-y-4 lg:py-4">
        {/* Top Fold: Hero + Embedded Provenance Strip (Left) & Visual + 2x2 Pipeline (Right) */}
        <div className="grid gap-6 lg:grid-cols-12 lg:items-stretch lg:gap-4">
          <section id="overview-hero" className="obsidian-card flex flex-col justify-between gap-5 p-6 lg:col-span-7 lg:gap-3.5 lg:p-5">
            <div className="space-y-3.5 lg:space-y-2.5">
              <p className="inline-flex items-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--accent-tint)] px-2.5 py-1 text-xs font-semibold text-[var(--accent-primary)]">
                IBM Granite + Citation-Grounded RAG
              </p>
              <h1 className="font-editorial text-3xl font-semibold leading-tight text-[var(--text-primary)] sm:text-4xl lg:text-[2.15rem] lg:leading-[1.14]">
                Multilingual Academic Translation Without Structural Loss
              </h1>
              <p className="max-w-2xl text-sm leading-relaxed text-[var(--text-secondary)] sm:text-base lg:text-[14.5px] lg:leading-relaxed">
                MATLP_AI empowers universities, researchers, and students to translate complex
                course materials across 22+ scripts, protect sensitive academic data, and study with
                verified page-level citations.
              </p>
              <div className="flex flex-col gap-2.5 pt-1 sm:flex-row">
                <Link to={ctaDestination} className="cobalt-cta inline-flex min-h-11 items-center justify-center gap-2 rounded-md px-5 text-sm font-semibold lg:min-h-10">
                  <span>{isAuthenticated ? "Enter Academic Workspace" : "Get Started"}</span>
                  <ArrowRight className="h-4 w-4" aria-hidden="true"/>
                </Link>
                <Link to="/register" className="inline-flex min-h-11 items-center justify-center rounded-md border border-[var(--border-strong)] bg-[var(--bg-input)] px-5 text-sm font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-card-elevated)] lg:min-h-10">
                  Create Scholar Account
                </Link>
              </div>
            </div>

            {/* Integrated Provenance Metrics Footer Strip */}
            <div id="overview-metrics" className="grid grid-cols-1 gap-3 border-t border-[var(--border-subtle)] pt-3.5 sm:grid-cols-3">
              <div>
                <p className="tabular-nums text-xl font-bold text-[var(--text-primary)] lg:text-2xl">
                  22+
                </p>
                <p className="text-xs font-medium text-[var(--text-secondary)]">
                  Indian &amp; global scripts supported
                </p>
              </div>
              <div>
                <p className="tabular-nums text-xl font-bold text-[var(--text-primary)] lg:text-2xl">
                  100%
                </p>
                <p className="text-xs font-medium text-[var(--text-secondary)]">
                  Page &amp; citation provenance
                </p>
              </div>
              <div>
                <p className="tabular-nums text-xl font-bold text-[var(--accent-primary)] lg:text-2xl">
                  Zero
                </p>
                <p className="text-xs font-medium text-[var(--text-secondary)]">
                  Browser token persistence
                </p>
              </div>
            </div>
          </section>

          {/* Right Column: Compact Archive Frame + 2x2 Scholarly Workflow */}
          <section id="overview-workflow" className="flex flex-col justify-between gap-4 lg:col-span-5 lg:gap-3">
            <div className="overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)]">
              <img src="/editorial/hero-archive.jpg" alt="Academic manuscript archive" className="aspect-[16/9] w-full object-cover lg:h-32"/>
            </div>

            <div className="grid flex-1 grid-cols-1 gap-3 sm:grid-cols-2 lg:gap-2.5">
              {WORKFLOW_STEPS.map((item) => (<div key={item.step} className="obsidian-card flex flex-col justify-center p-4 lg:p-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="tabular-nums text-[11px] font-bold text-[var(--accent-primary)]">
                      STEP {item.step}
                    </span>
                  </div>
                  <h2 className="mt-1 text-sm font-semibold text-[var(--text-primary)]">
                    {item.title}
                  </h2>
                  <p className="mt-0.5 text-xs leading-snug text-[var(--text-secondary)]">
                    {item.desc}
                  </p>
                </div>))}
            </div>
          </section>
        </div>

        {/* Studios Compact 2x4 Grid */}
        <section id="overview-studios" className="space-y-3 lg:space-y-2.5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="font-editorial text-xl font-semibold text-[var(--text-primary)] lg:text-lg">
              Eight Connected Academic Studios
            </h2>
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-primary)]">
              End-to-End Scholarly Modules
            </span>
          </div>

          <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4 lg:gap-2.5">
            {CAPABILITIES.map((cap) => {
            const Icon = cap.icon;
            return (<Link key={cap.title} to={isAuthenticated ? cap.to : "/login"} className="obsidian-card flex flex-col justify-between p-4 transition-colors hover:border-[var(--border-accent)] lg:p-3.5">
                  <div>
                    <div className="flex items-center gap-2.5">
                      <span className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] text-[var(--accent-primary)]">
                        <Icon className="h-3.5 w-3.5" aria-hidden="true"/>
                      </span>
                      <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                        {cap.title}
                      </h3>
                    </div>
                    <p className="mt-2 text-xs leading-relaxed text-[var(--text-secondary)]">
                      {cap.desc}
                    </p>
                  </div>
                  <span className="mt-2.5 inline-flex items-center gap-1 text-[11px] font-semibold text-[var(--accent-primary)]">
                    Open module <ArrowRight className="h-3 w-3" aria-hidden="true"/>
                  </span>
                </Link>);
        })}
          </div>
        </section>
      </main>
    </div>);
}
