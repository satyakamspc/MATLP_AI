import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { BookOpen, Compass, Download, FileText, HelpCircle, Languages, LayoutGrid, LogOut, Menu, Moon, Settings, ShieldCheck, Sparkles, Sun, X, } from "lucide-react";
import { useAuth } from "../contexts/AuthContext";
const NAV_ITEMS = [
    { to: "/", label: "Dashboard", icon: LayoutGrid, end: true },
    { to: "/assistant", label: "Learning AI", icon: Sparkles },
    { to: "/documents", label: "Documents", icon: FileText },
    { to: "/privacy", label: "Privacy Review", icon: ShieldCheck },
    { to: "/translations", label: "Translations", icon: Languages },
    { to: "/glossary", label: "Glossary", icon: BookOpen },
    { to: "/quizzes", label: "Quizzes", icon: HelpCircle },
    { to: "/exports", label: "Export Center", icon: Download },
    { to: "/settings", label: "Settings", icon: Settings },
];
function resolvePageTitle(pathname) {
    if (pathname === "/" || pathname === "/dashboard")
        return "Dashboard";
    if (pathname.startsWith("/documents") && pathname.includes("/privacy"))
        return "Privacy Review";
    if (pathname.startsWith("/documents") && pathname.includes("/translations"))
        return "Translations";
    const found = NAV_ITEMS.find((item) => item.to !== "/" && pathname.startsWith(item.to));
    return found?.label ?? "Workspace";
}
export function AppShell() {
    const { user, colorScheme, setColorScheme, logout } = useAuth();
    const navigate = useNavigate();
    const location = useLocation();
    const [navOpen, setNavOpen] = useState(false);
    const firstName = user?.full_name?.trim().split(/\s+/)[0] ||
        user?.username ||
        user?.email.split("@")[0] ||
        "Scholar";
    const activePageTitle = resolvePageTitle(location.pathname);
    useEffect(() => {
        setNavOpen(false);
    }, [location.pathname]);
    useEffect(() => {
        if (!navOpen)
            return;
        const handleKeyDown = (e) => {
            if (e.key === "Escape")
                setNavOpen(false);
        };
        window.addEventListener("keydown", handleKeyDown);
        return () => window.removeEventListener("keydown", handleKeyDown);
    }, [navOpen]);
    const toggleScheme = (target) => {
        setColorScheme(target);
    };
    const handleLogout = async () => {
        setNavOpen(false);
        await logout(false);
        navigate("/login", { replace: true });
    };
    return (<div className="paper-shell min-h-dvh bg-[var(--bg-viewport)] text-[var(--text-primary)]">
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>

      {/* Persistent Compact Top Bar with Hamburger Toggle */}
      <header className="sticky top-0 z-50 border-b border-[var(--border-subtle)] bg-[var(--bg-card)]">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-3 px-3 sm:h-16 sm:px-6">
          <div className="flex min-w-0 items-center gap-2.5 sm:gap-3">
            <button type="button" onClick={() => setNavOpen((prev) => !prev)} aria-label={navOpen ? "Close navigation menu" : "Open navigation menu"} aria-expanded={navOpen} aria-controls="workspace-nav-drawer" className="inline-flex min-h-11 min-w-11 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-card-elevated)]">
              {navOpen ? (<X className="h-5 w-5" aria-hidden="true"/>) : (<Menu className="h-5 w-5" aria-hidden="true"/>)}
            </button>

            <Link to="/" className="flex min-w-0 items-center gap-2 text-sm font-bold tracking-tight text-[var(--text-primary)] sm:text-base">
              <span className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[var(--accent-primary)] text-[var(--cta-text)]">
                <Languages className="h-4 w-4" aria-hidden="true"/>
              </span>
              <span className="font-editorial text-lg font-semibold">MATLP_AI</span>
            </Link>

            <span className="hidden text-xs font-medium text-[var(--text-muted)] sm:inline-block" aria-hidden="true">
              /
            </span>
            <span className="hidden truncate text-xs font-semibold text-[var(--text-secondary)] sm:inline-block">
              {activePageTitle}
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-2 sm:gap-3">
            <span className="hidden text-xs font-medium text-[var(--text-secondary)] md:inline-block">
              Welcome back, {firstName}
            </span>

            <div role="group" aria-label="Color theme" className="inline-flex items-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-0.5">
              <button type="button" onClick={() => toggleScheme("light")} aria-pressed={colorScheme === "light"} aria-label="Use light theme" className={`inline-flex h-9 w-9 items-center justify-center rounded-sm transition-colors ${colorScheme === "light"
            ? "bg-[var(--pill-active-bg)] text-[var(--pill-active-text)]"
            : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"}`}>
                <Sun className="h-4 w-4" aria-hidden="true"/>
              </button>
              <button type="button" onClick={() => toggleScheme("dark")} aria-pressed={colorScheme === "dark"} aria-label="Use dark theme" className={`inline-flex h-9 w-9 items-center justify-center rounded-sm transition-colors ${colorScheme === "dark"
            ? "bg-[var(--pill-active-bg)] text-[var(--pill-active-text)]"
            : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"}`}>
                <Moon className="h-4 w-4" aria-hidden="true"/>
              </button>
            </div>

            <button type="button" onClick={handleLogout} className="inline-flex min-h-10 items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 text-xs font-semibold text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-card-elevated)] sm:px-3.5">
              <LogOut className="h-3.5 w-3.5" aria-hidden="true"/>
              <span className="hidden xs:inline sm:inline">Sign out</span>
            </button>
          </div>
        </div>
      </header>

      {/* Slide-out Navigation Drawer (triggered by hamburger on all screen sizes) */}
      {navOpen ? (<div className="fixed inset-x-0 top-14 bottom-0 z-40 flex sm:top-16">
          <div className="fixed inset-x-0 top-14 bottom-0 bg-[#121413]/45 sm:top-16" onClick={() => setNavOpen(false)} aria-hidden="true"/>
          <aside id="workspace-nav-drawer" aria-label="Workspace navigation" className="matlp-drawer-panel relative z-10 flex h-full w-72 max-w-[85vw] flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-card)] sm:w-80">
            <div className="border-b border-[var(--border-subtle)] px-4 py-3.5">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Academic Workspace
              </p>
              <p className="mt-0.5 truncate text-sm font-semibold text-[var(--text-primary)]">
                {user?.full_name || firstName}
              </p>
              <p className="truncate text-xs text-[var(--text-muted)]">{user?.email}</p>
            </div>

            <nav aria-label="Primary" className="matlp-scroll flex-1 overflow-y-auto p-3">
              <ul className="space-y-1">
                {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                return (<li key={item.to}>
                      <NavLink to={item.to} end={item.end} onClick={() => setNavOpen(false)} className={({ isActive }) => `flex min-h-11 items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors ${isActive
                        ? "bg-[var(--pill-active-bg)] text-[var(--pill-active-text)] font-semibold"
                        : "text-[var(--text-secondary)] hover:bg-[var(--bg-card-elevated)] hover:text-[var(--text-primary)]"}`}>
                        <Icon className="h-4 w-4 shrink-0" aria-hidden="true"/>
                        <span className="truncate">{item.label}</span>
                      </NavLink>
                    </li>);
            })}
              </ul>
            </nav>

            <div className="space-y-2 border-t border-[var(--border-subtle)] p-3">
              <Link to="/showcase" onClick={() => setNavOpen(false)} className="flex min-h-10 items-center gap-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs font-semibold text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-card-elevated)] hover:text-[var(--text-primary)]">
                <Compass className="h-4 w-4 shrink-0 text-[var(--accent-primary)]" aria-hidden="true"/>
                <span>Platform Overview</span>
              </Link>
            </div>
          </aside>
        </div>) : null}

      {/* Main Content Container */}
      <main id="main-content" tabIndex={-1} className="mx-auto min-w-0 max-w-[1440px] px-3 py-5 outline-none sm:px-6 sm:py-6">
        <Outlet />
      </main>
    </div>);
}
