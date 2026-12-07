import React, { useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { ArrowRight, CheckCircle2, Eye, EyeOff, Languages } from "lucide-react";
import { useAuth } from "../contexts/AuthContext";
import { normalizeApiError } from "../api/client";
import { ErrorBanner } from "../components/FeedbackPrimitives";
export function LoginPage() {
    const { login } = useAuth();
    const navigate = useNavigate();
    const location = useLocation();
    const [email, setEmail] = useState("");
    const [password, setPassword] = useState("");
    const [showPassword, setShowPassword] = useState(false);
    const [submitting, setSubmitting] = useState(false);
    const [error, setError] = useState(null);
    const redirectTo = location.state?.from || "/";
    const handleSubmit = async (e) => {
        e.preventDefault();
        setError(null);
        setSubmitting(true);
        try {
            await login(email.trim(), password);
            navigate(redirectTo, { replace: true });
        }
        catch (err) {
            setError(normalizeApiError(err).message);
        }
        finally {
            setSubmitting(false);
        }
    };
    return (<div className="paper-shell flex min-h-screen items-center justify-center bg-[var(--bg-viewport)] p-4 sm:p-6">
      <div className="grid w-full max-w-4xl overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] lg:grid-cols-2">
        <div className="flex flex-col justify-between border-b border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] p-6 sm:p-8 lg:border-r lg:border-b-0">
          <div>
            <Link to="/" className="inline-flex items-center gap-2.5 text-sm font-bold text-[var(--text-primary)]">
              <span className="inline-flex h-8 w-8 items-center justify-center rounded-md bg-[var(--accent-primary)] text-[var(--cta-text)]">
                <Languages className="h-4 w-4" aria-hidden="true"/>
              </span>
              <span className="font-editorial text-xl font-semibold">MATLP_AI</span>
            </Link>

            <h1 className="font-editorial mt-7 text-2xl font-semibold leading-snug text-[var(--text-primary)] sm:text-3xl">
              Academic Translation &amp; Learning Workspace
            </h1>
            <p className="mt-3 text-sm leading-relaxed text-[var(--text-secondary)]">
              Translate technical course documents into Indian and global languages with privacy
              masking, terminology glossaries, RAG-grounded explanations, quizzes, and voice
              learning.
            </p>
          </div>

          <div className="mt-8 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-4 text-xs">
            <div className="flex items-center gap-2 font-semibold text-[var(--text-primary)]">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-[var(--accent-primary)]" aria-hidden="true"/>
              <span>Zero-persistence JWT tokens</span>
            </div>
            <p className="mt-1.5 leading-relaxed text-[var(--text-secondary)]">
              Access tokens remain strictly in memory while rotating HttpOnly refresh cookies isolate
              your session securely.
            </p>
          </div>
        </div>

        <main className="p-6 sm:p-8">
          <p className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Workspace Access
          </p>
          <h2 className="font-editorial mt-1 text-2xl font-semibold text-[var(--text-primary)]">
            Sign in
          </h2>
          <p className="mt-1 text-sm text-[var(--text-secondary)]">
            Access your academic documents, translations, and study sessions.
          </p>

          <form onSubmit={handleSubmit} className="mt-6 space-y-4">
            {error ? <ErrorBanner title="Authentication failed" message={error}/> : null}

            <div>
              <label htmlFor="login-email" className="mb-1.5 block text-xs font-semibold text-[var(--text-secondary)]">
                Email address
              </label>
              <input id="login-email" name="email" type="email" required autoComplete="email" autoCorrect="off" autoCapitalize="none" spellCheck={false} value={email} onChange={(e) => {
            setEmail(e.target.value);
            setError(null);
        }} placeholder="Enter your email" className="min-h-11 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-input)] px-3.5 text-sm text-[var(--text-primary)]"/>
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <label htmlFor="login-password" className="text-xs font-semibold text-[var(--text-secondary)]">
                  Password
                </label>
                <button type="button" onClick={() => setShowPassword((prev) => !prev)} aria-pressed={showPassword} className="inline-flex min-h-8 items-center gap-1 px-1 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
                  {showPassword ? (<>
                      <EyeOff className="h-3.5 w-3.5" aria-hidden="true"/>
                      <span>Hide</span>
                    </>) : (<>
                      <Eye className="h-3.5 w-3.5" aria-hidden="true"/>
                      <span>Show</span>
                    </>)}
                </button>
              </div>
              <input id="login-password" name="password" type={showPassword ? "text" : "password"} required autoComplete="current-password" value={password} onChange={(e) => {
            setPassword(e.target.value);
            setError(null);
        }} placeholder="Enter your password" className="min-h-11 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-input)] px-3.5 text-sm text-[var(--text-primary)]"/>
            </div>

            <button type="submit" disabled={submitting} className="cobalt-cta min-h-11 mt-2 inline-flex w-full items-center justify-center gap-2 rounded-md px-5 text-sm font-semibold disabled:opacity-60">
              <span>{submitting ? "Signing in..." : "Sign in to Workspace"}</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true"/>
            </button>
          </form>

          <p className="mt-6 text-center text-sm text-[var(--text-secondary)]">
            New to MATLP AI?{" "}
            <Link to="/register" className="font-semibold text-[var(--accent-primary)] hover:underline">
              Create a student account
            </Link>
          </p>
        </main>
      </div>
    </div>);
}
