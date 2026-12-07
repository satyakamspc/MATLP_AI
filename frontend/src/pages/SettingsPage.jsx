import React, { useCallback, useEffect, useState } from "react";
import { KeyRound, Save, Shield, Trash2, Users } from "lucide-react";
import { normalizeApiError } from "../api/client";
import { authService, translationService, voiceService } from "../api/services";
import { LoadingState } from "../components/FeedbackPrimitives";
import { FilenameText } from "../components/FilenameText";
import { useAuth } from "../contexts/AuthContext";
import { useToast } from "../contexts/ToastContext";
export function SettingsPage() {
    const { user, colorScheme, setColorScheme, updateProfile, logout, sessionRevision } = useAuth();
    const { notify, dismissByKey } = useToast();
    const [loading, setLoading] = useState(true);
    const [sessions, setSessions] = useState([]);
    const [audioAssets, setAudioAssets] = useState([]);
    const [languages, setLanguages] = useState([]);
    const [adminUsers, setAdminUsers] = useState([]);
    const [fullName, setFullName] = useState(user?.full_name ?? "");
    const [prefLang, setPrefLang] = useState(typeof user?.preferences?.target_language === "string"
        ? user.preferences.target_language
        : "hi");
    const [prefSpeed, setPrefSpeed] = useState(typeof user?.preferences?.tts_speed === "number" ? user.preferences.tts_speed : 1.0);
    const [prefAudioRetention, setPrefAudioRetention] = useState(typeof user?.preferences?.audio_retention === "boolean"
        ? user.preferences.audio_retention
        : true);
    const [prefPrivacyMode, setPrefPrivacyMode] = useState(typeof user?.preferences?.privacy_default_mode === "string"
        ? user.preferences.privacy_default_mode
        : "placeholder");
    const [savingProfile, setSavingProfile] = useState(false);
    const [currentPassword, setCurrentPassword] = useState("");
    const [newPassword, setNewPassword] = useState("");
    const [changingPassword, setChangingPassword] = useState(false);
    const loadSettingsData = useCallback(async () => {
        setLoading(true);
        dismissByKey("settings-error");
        try {
            const [sessRes, audioRes, langsRes] = await Promise.all([
                authService.listSessions(),
                voiceService.listAudio(),
                translationService.languages(),
            ]);
            setSessions(sessRes.sessions);
            setAudioAssets(audioRes.audio_assets);
            setLanguages(langsRes.languages);
            if (user?.role === "admin") {
                const usersRes = await authService.listAdminUsers().catch(() => ({ users: [], total: 0 }));
                setAdminUsers(usersRes.users);
            }
        }
        catch (err) {
            notify("Failed to load settings", {
                description: normalizeApiError(err).message,
                tone: "error",
                dedupKey: "settings-error",
                action: { label: "Retry", onClick: () => void loadSettingsData() },
            });
        }
        finally {
            setLoading(false);
        }
    }, [dismissByKey, notify, user?.role]);
    useEffect(() => {
        void loadSettingsData();
    }, [loadSettingsData, sessionRevision]);
    const handleSaveProfile = async (e) => {
        e.preventDefault();
        setSavingProfile(true);
        try {
            await updateProfile({
                full_name: fullName.trim() || undefined,
                preferences: {
                    target_language: prefLang,
                    tts_speed: prefSpeed,
                    audio_retention: prefAudioRetention,
                    privacy_default_mode: prefPrivacyMode,
                },
            });
            notify("Preferences saved", { tone: "success" });
        }
        catch (err) {
            notify("Save failed", { description: normalizeApiError(err).message, tone: "error" });
        }
        finally {
            setSavingProfile(false);
        }
    };
    const handlePasswordChange = async (e) => {
        e.preventDefault();
        if (newPassword.length < 8) {
            notify("Password too short", { description: "Minimum 8 characters required.", tone: "error" });
            return;
        }
        setChangingPassword(true);
        try {
            await authService.changePassword({
                current_password: currentPassword,
                new_password: newPassword,
            });
            setCurrentPassword("");
            setNewPassword("");
            notify("Password updated", {
                description: "Other active refresh sessions were revoked.",
                tone: "success",
            });
            await loadSettingsData();
        }
        catch (err) {
            notify("Password update failed", {
                description: normalizeApiError(err).message,
                tone: "error",
            });
        }
        finally {
            setChangingPassword(false);
        }
    };
    if (loading)
        return <LoadingState label="Loading account settings..."/>;
    return (<div className="space-y-5">
      <div>
        <h1 className="font-editorial text-2xl font-semibold text-[var(--text-primary)] sm:text-3xl">
          Profile, Preferences &amp; Security
        </h1>
        <p className="text-xs text-[var(--text-secondary)]">
          Manage your language defaults, voice retention privacy, appearance, and active JWT sessions
        </p>
      </div>

      <div className="grid gap-5 xl:grid-cols-12">
        {/* Profile & Preferences */}
        <form onSubmit={handleSaveProfile} className="obsidian-card space-y-4 p-5 xl:col-span-6">
          <h2 className="text-base font-semibold text-[var(--text-primary)]">
            Academic Preferences
          </h2>

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="set-email" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Account Email
              </label>
              <input id="set-email" disabled value={user?.email ?? ""} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-muted)]"/>
            </div>

            <div>
              <label htmlFor="set-fullname" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Full Name
              </label>
              <input id="set-fullname" value={fullName} onChange={(e) => setFullName(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="set-lang" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Preferred Target Language
              </label>
              <select id="set-lang" value={prefLang} onChange={(e) => setPrefLang(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                {languages.map((l) => (<option key={l.code} value={l.code}>
                    {l.name} ({l.native_name})
                  </option>))}
              </select>
            </div>

            <div>
              <label htmlFor="set-privacy" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Default PII Masking Strategy
              </label>
              <select id="set-privacy" value={prefPrivacyMode} onChange={(e) => setPrefPrivacyMode(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                <option value="placeholder">Placeholder ([EMAIL_1])</option>
                <option value="pseudonym">Reversible Pseudonym</option>
                <option value="redact">Full Redaction</option>
              </select>
            </div>
          </div>

          <div>
            <label htmlFor="set-speed" className="mb-1 flex justify-between text-xs text-[var(--text-secondary)]">
              <span>Default Voice Speed</span>
              <span className="tabular-nums font-semibold text-[var(--text-primary)]">
                {prefSpeed.toFixed(2)}x
              </span>
            </label>
            <input id="set-speed" type="range" min={0.5} max={2.0} step={0.05} value={prefSpeed} onChange={(e) => setPrefSpeed(Number(e.target.value))} className="w-full accent-[var(--accent-primary)]"/>
          </div>

          <div className="flex items-center gap-2.5">
            <input id="set-audio-retention" type="checkbox" checked={prefAudioRetention} onChange={(e) => setPrefAudioRetention(e.target.checked)} className="h-4 w-4 accent-[var(--accent-primary)]"/>
            <label htmlFor="set-audio-retention" className="text-xs text-[var(--text-secondary)]">
              Retain voice recordings in private user storage for replay
            </label>
          </div>

          <fieldset className="space-y-2 border-t border-[var(--border-subtle)] pt-3">
            <legend className="text-xs font-semibold text-[var(--text-primary)]">
              Appearance Theme
            </legend>
            <div className="grid grid-cols-3 gap-2">
              {[
            ["dark", "Dark"],
            ["light", "Light"],
            ["light dark", "System"],
        ].map(([scheme, label]) => (<button key={scheme} type="button" onClick={() => setColorScheme(scheme)} aria-pressed={colorScheme === scheme} className={`min-h-11 rounded-md border text-xs font-semibold transition sm:min-h-10 ${colorScheme === scheme
                ? "obsidian-card-active text-[var(--text-primary)]"
                : "border-[var(--border-subtle)] bg-[var(--bg-input)] text-[var(--text-secondary)]"}`}>
                  {label}
                </button>))}
            </div>
          </fieldset>

          <button type="submit" disabled={savingProfile} className="cobalt-cta min-h-10 inline-flex items-center gap-2 rounded-md px-5 text-xs font-semibold disabled:opacity-60">
            <Save className="h-4 w-4" aria-hidden="true"/>
            <span>{savingProfile ? "Saving..." : "Save Preferences"}</span>
          </button>
        </form>

        {/* Security & Password */}
        <div className="space-y-4 xl:col-span-6">
          <form onSubmit={handlePasswordChange} className="obsidian-card space-y-3.5 p-5">
            <div className="flex items-center gap-2">
              <KeyRound className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true"/>
              <h2 className="text-base font-semibold text-[var(--text-primary)]">Change Password</h2>
            </div>

            <div>
              <label htmlFor="cur-pwd" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Current Password
              </label>
              <input id="cur-pwd" type="password" required autoComplete="current-password" value={currentPassword} onChange={(e) => setCurrentPassword(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
            </div>

            <div>
              <label htmlFor="new-pwd" className="mb-1 block text-xs text-[var(--text-secondary)]">
                New Password (minimum 8 characters)
              </label>
              <input id="new-pwd" type="password" required minLength={8} autoComplete="new-password" value={newPassword} onChange={(e) => setNewPassword(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
            </div>

            <button type="submit" disabled={changingPassword} className="min-h-9 rounded-md border border-[var(--border-accent)] bg-[var(--bg-card-elevated)] px-4 text-xs font-semibold text-[var(--text-primary)] disabled:opacity-60">
              {changingPassword ? "Updating..." : "Update Password"}
            </button>
          </form>

          {/* Active Sessions */}
          <section className="obsidian-card space-y-3 p-5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Shield className="h-4 w-4 text-[var(--status-success)]" aria-hidden="true"/>
                <h2 className="text-base font-semibold text-[var(--text-primary)]">
                  Active Sessions ({sessions.length})
                </h2>
              </div>
              {sessions.length > 0 ? (<button type="button" onClick={() => void logout(true)} className="rounded-md border border-[var(--status-danger)]/40 bg-[var(--status-danger-bg)] px-2.5 py-1 text-xs font-semibold text-[var(--status-danger)]">
                  Sign out all sessions
                </button>) : null}
            </div>
            {sessions.length === 0 ? (<p className="text-xs text-[var(--text-muted)]">No active refresh sessions.</p>) : (<ul className="space-y-2">
                {sessions.map((s) => (<li key={s.session_id} className="flex items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3 text-xs">
                    <div className="min-w-0">
                      <p className="truncate font-semibold text-[var(--text-primary)]">
                        {s.user_agent || "Browser Session"}
                      </p>
                      <p className="text-[11px] text-[var(--text-muted)]">
                        Issued {new Date(s.issued_at).toLocaleString()} · Expires{" "}
                        {new Date(s.expires_at).toLocaleDateString()}
                      </p>
                    </div>
                    <button type="button" onClick={async () => {
                    await authService.revokeSession(s.session_id);
                    notify("Session revoked", { tone: "success" });
                    await loadSettingsData();
                }} className="rounded-md bg-[var(--status-danger-bg)] px-2.5 py-1 font-semibold text-[var(--status-danger)]">
                      Revoke
                    </button>
                  </li>))}
              </ul>)}
          </section>
        </div>
      </div>

      {/* Retained Voice Audio Privacy Cleanup */}
      <section className="obsidian-card space-y-3 p-5">
        <h2 className="text-base font-semibold text-[var(--text-primary)]">
          Retained Voice Audio Clips ({audioAssets.length})
        </h2>
        {audioAssets.length === 0 ? (<p className="text-xs text-[var(--text-muted)]">No stored voice recordings.</p>) : (<div className="matlp-scroll grid max-h-72 gap-2.5 overflow-y-auto pr-1 sm:grid-cols-2 lg:grid-cols-3">
            {audioAssets.map((a) => (<div key={a.audio_id} className="flex min-w-0 items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3 text-xs">
                <div className="min-w-0 flex-1">
                  <FilenameText filename={a.filename} mode="truncate" className="font-semibold text-[var(--text-primary)]"/>
                  <p className="text-[11px] text-[var(--text-muted)]">
                    {a.role} · {(a.file_size_bytes / 1024).toFixed(1)} KB
                  </p>
                </div>
                <button type="button" onClick={async () => {
                    await voiceService.deleteAudio(a.audio_id);
                    notify("Audio clip deleted", { tone: "success" });
                    await loadSettingsData();
                }} aria-label={`Delete audio ${a.filename}`} className="shrink-0 rounded-md p-1.5 text-[var(--text-muted)] hover:text-[var(--status-danger)]">
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true"/>
                </button>
              </div>))}
          </div>)}
      </section>

      {/* Admin Only Directory */}
      {user?.role === "admin" && adminUsers.length > 0 ? (<section className="obsidian-card space-y-3 p-5">
          <div className="flex items-center gap-2">
            <Users className="h-4 w-4 text-[var(--status-violet)]" aria-hidden="true"/>
            <h2 className="text-base font-semibold text-[var(--text-primary)]">
              Admin User Directory ({adminUsers.length})
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <caption className="visually-hidden">Registered platform users</caption>
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                  <th scope="col" className="pb-2">Email</th>
                  <th scope="col" className="pb-2">Name</th>
                  <th scope="col" className="pb-2">Role</th>
                  <th scope="col" className="pb-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {adminUsers.map((u) => (<tr key={u.id}>
                    <td className="py-2 font-medium text-[var(--text-primary)]">{u.email}</td>
                    <td className="py-2 text-[var(--text-secondary)]">{u.full_name || "—"}</td>
                    <td className="py-2 uppercase text-[var(--status-violet)]">{u.role}</td>
                    <td className="py-2 text-[var(--status-success)]">
                      {u.is_active ? "Active" : "Inactive"}
                    </td>
                  </tr>))}
              </tbody>
            </table>
          </div>
        </section>) : null}
    </div>);
}
