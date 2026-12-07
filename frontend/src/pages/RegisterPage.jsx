import React, { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ArrowRight, Eye, EyeOff, Languages } from "lucide-react";
import { useAuth } from "../contexts/AuthContext";
import { normalizeApiError } from "../api/client";
import { ErrorBanner } from "../components/FeedbackPrimitives";
export function RegisterPage() {
    const { register } = useAuth();
    const navigate = useNavigate();
    const [fullName, setFullName] = useState("");
    const [username, setUsername] = useState("");
    const [email, setEmail] = useState("");
    const [password, setPassword] = useState("");
    const [showPassword, setShowPassword] = useState(false);
    const [submitting, setSubmitting] = useState(false);
    const [error, setError] = useState(null);
    const handleSubmit = async (e) => {
        e.preventDefault();
        setError(null);
        setSubmitting(true);
        try {
            await register({
                email: email.trim(),
                password,
                full_name: fullName.trim() || undefined,
                username: username.trim() || undefined,
            });
            navigate("/", { replace: true });
        }
        catch (err) {
            setError(normalizeApiError(err).message);
        }
        finally {
            setSubmitting(false);
        }
    };
    return (<div className="paper-shell flex min-h-screen items-center justify-center bg-[var(--bg-viewport)] p-4 sm:p-6">
      <div className="w-full max-w-lg rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-6 sm:p-8">
        <div className="border-b border-[var(--border-subtle)] pb-5">
          <Link to="/" className="inline-flex items-center gap-2 text-xs font-bold text-[var(--text-primary)]">
            <span className="inline-flex h-7 w-7 items-center justify-center rounded-md bg-[var(--accent-primary)] text-[var(--cta-text)]">
              <Languages className="h-3.5 w-3.5" aria-hidden="true"/>
            </span>
            <span className="font-editorial text-lg font-semibold">MATLP_AI</span>
          </Link>
          <h1 className="font-editorial mt-4 text-2xl font-semibold text-[var(--text-primary)]">
            Create Account
          </h1>
          <p className="mt-1 text-sm text-[var(--text-secondary)]">
            Join MATLP AI Multilingual Course Content Platform
          </p>
        </div>

        <form onSubmit={handleSubmit} className="mt-6 space-y-4">
          {error ? <ErrorBanner title="Registration failed" message={error}/> : null}

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="reg-fullname" className="mb-1.5 block text-xs font-semibold text-[var(--text-secondary)]">
                Full name
              </label>
              <input id="reg-fullname" name="full_name" type="text" autoComplete="name" value={fullName} onChange={(e) => setFullName(e.target.value)} placeholder="Your Name" className="min-h-11 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-input)] px-3.5 text-sm text-[var(--text-primary)]"/>
            </div>

            <div>
              <label htmlFor="reg-username" className="mb-1.5 block text-xs font-semibold text-[var(--text-secondary)]">
                Username (optional)
              </label>
              <input id="reg-username" name="username" type="text" minLength={3} pattern="^[a-zA-Z0-9_.-]+$" autoComplete="username" autoCapitalize="none" spellCheck={false} value={username} onChange={(e) => setUsername(e.target.value)} placeholder="username" className="min-h-11 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-input)] px-3.5 text-sm text-[var(--text-primary)]"/>
            </div>
          </div>

          <div>
            <label htmlFor="reg-email" className="mb-1.5 block text-xs font-semibold text-[var(--text-secondary)]">
              Email address
            </label>
            <input id="reg-email" name="email" type="email" required autoComplete="email" autoCapitalize="none" spellCheck={false} value={email} onChange={(e) => {
            setEmail(e.target.value);
            setError(null);
        }} placeholder="Enter your email" className="min-h-11 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-input)] px-3.5 text-sm text-[var(--text-primary)]"/>
          </div>

          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <label htmlFor="reg-password" className="text-xs font-semibold text-[var(--text-secondary)]">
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
            <p id="reg-password-hint" className="mb-1.5 text-xs text-[var(--text-muted)]">
              Minimum 8 characters. Mix letters, digits, and symbols for strong security.
            </p>
            <input id="reg-password" name="password" type={showPassword ? "text" : "password"} required minLength={8} autoComplete="new-password" aria-describedby="reg-password-hint" value={password} onChange={(e) => {
            setPassword(e.target.value);
            setError(null);
        }} className="min-h-11 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-input)] px-3.5 text-sm text-[var(--text-primary)]"/>
          </div>

          <button type="submit" disabled={submitting} className="cobalt-cta min-h-11 mt-2 inline-flex w-full items-center justify-center gap-2 rounded-md px-5 text-sm font-semibold disabled:opacity-60">
            <span>{submitting ? "Creating workspace..." : "Create Account"}</span>
            <ArrowRight className="h-4 w-4" aria-hidden="true"/>
          </button>
        </form>

        <p className="mt-6 text-center text-sm text-[var(--text-secondary)]">
          Already registered?{" "}
          <Link to="/login" className="font-semibold text-[var(--accent-primary)] hover:underline">
            Sign in
          </Link>
        </p>
      </div>
    </div>);
}
