import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AxiosError, AxiosHeaders } from "axios";
import { AppRoutes } from "../App";
import { getInMemoryAccessToken, normalizeApiError, setInMemoryAccessToken, } from "../api/client";
import * as clientModule from "../api/client";
import { authService, documentService, exportService, glossaryService, learningService, translationService } from "../api/services";
import { AuthProvider } from "../contexts/AuthContext";
import { ToastProvider } from "../contexts/ToastContext";
describe("Authentication, Token Memory Isolation & Error Normalization", () => {
    beforeEach(() => {
        vi.restoreAllMocks();
        localStorage.clear();
        setInMemoryAccessToken(null);
    });
    it("normalizes backend ErrorResponse and 429 retry-after headers", () => {
        const err = new AxiosError("Too Many Requests", "ERR_BAD_REQUEST", undefined, undefined, {
            status: 429,
            statusText: "Too Many Requests",
            headers: new AxiosHeaders({ "retry-after": "18" }),
            config: { headers: new AxiosHeaders() },
            data: { error_code: "rate_limited", message: "Rate limit exceeded", details: {} },
        });
        const normalized = normalizeApiError(err);
        expect(normalized.status).toBe(429);
        expect(normalized.code).toBe("rate_limited");
        expect(normalized.retryAfterSeconds).toBe(18);
    });
    it("surfaces 45000ms Axios request timeout errors cleanly", () => {
        const timeoutErr = new AxiosError("timeout of 45000ms exceeded", "ECONNABORTED");
        const normalized = normalizeApiError(timeoutErr);
        expect(normalized.status).toBe(0);
        expect(normalized.code).toBe("network_error");
        expect(normalized.message).toContain("45000ms");
    });
    it("renders MATLP_AI overview at / with toggleable hamburger drawer", async () => {
        vi.spyOn(clientModule, "refreshAccessToken").mockResolvedValue(null);
        render(<ToastProvider>
        <AuthProvider>
          <MemoryRouter initialEntries={["/"]}>
            <AppRoutes />
          </MemoryRouter>
        </AuthProvider>
      </ToastProvider>);
        expect(await screen.findByRole("heading", { name: /Multilingual Academic Translation Without Structural Loss/i })).toBeInTheDocument();
        // Drawer is hidden until hamburger trigger is clicked
        expect(screen.queryByRole("complementary", { name: /site navigation/i })).not.toBeInTheDocument();
        const user = userEvent.setup();
        await user.click(screen.getByRole("button", { name: /open navigation menu/i }));
        expect(screen.getByRole("complementary", { name: /site navigation/i })).toBeInTheDocument();
        expect(screen.getByRole("link", { name: /sign in to workspace/i })).toBeInTheDocument();
        // Clicking the hamburger toggle button again closes the drawer
        await user.click(screen.getByRole("button", { name: /close navigation menu/i }));
        expect(screen.queryByRole("complementary", { name: /site navigation/i })).not.toBeInTheDocument();
    });
    it("supports workspace hamburger drawer toggle, active highlight, outside click, and route selection", async () => {
        vi.spyOn(clientModule, "refreshAccessToken").mockResolvedValue({
            access_token: "token-alice",
            refresh_token: "cookie",
            token_type: "bearer",
            expires_in_seconds: 900,
            user: {
                id: "usr_alice",
                email: "alice@example.com",
                username: "alice",
                full_name: "Alice Rao",
                role: "user",
                is_active: true,
                is_verified: true,
                preferences: {},
                created_at: "2026-01-01T00:00:00Z",
                last_login_at: null,
            },
        });
        vi.spyOn(documentService, "list").mockResolvedValue({ documents: [], total: 0 });
        vi.spyOn(learningService, "listConversations").mockResolvedValue({ conversations: [], total: 0 });
        vi.spyOn(exportService, "list").mockResolvedValue({ exports: [], total: 0 });
        vi.spyOn(translationService, "recent").mockResolvedValue({ translations: [], total: 0 });
        vi.spyOn(glossaryService, "list").mockResolvedValue({ entries: [], total: 0, glossary_version: "1" });
        render(<ToastProvider>
        <AuthProvider>
          <MemoryRouter initialEntries={["/"]}>
            <AppRoutes />
          </MemoryRouter>
        </AuthProvider>
      </ToastProvider>);
        expect(await screen.findByText(/Academic Control Center/i)).toBeInTheDocument();
        // Primary nav options are NOT permanently visible on screen
        expect(screen.queryByRole("navigation", { name: /primary/i })).not.toBeInTheDocument();
        const user = userEvent.setup();
        await user.click(screen.getByRole("button", { name: /open navigation menu/i }));
        const drawerNav = screen.getByRole("navigation", { name: /primary/i });
        expect(drawerNav).toBeInTheDocument();
        expect(screen.getByRole("link", { name: /^Learning AI$/i })).toBeInTheDocument();
        expect(screen.queryByRole("link", { name: "Voice Studio" })).not.toBeInTheDocument();
        expect(screen.getByRole("link", { name: /^Dashboard$/i })).toHaveAttribute("aria-current", "page");
        // Clicking outside the drawer closes it
        const backdrop = drawerNav.parentElement?.previousElementSibling;
        expect(backdrop).toBeTruthy();
        await user.click(backdrop);
        expect(screen.queryByRole("navigation", { name: /primary/i })).not.toBeInTheDocument();
        // Reopen drawer and select Documents — closes drawer and switches route
        await user.click(screen.getByRole("button", { name: /open navigation menu/i }));
        await user.click(screen.getByRole("link", { name: /^Documents$/i }));
        expect(screen.queryByRole("navigation", { name: /primary/i })).not.toBeInTheDocument();
    });
    it("redirects unauthenticated visitors from protected routes to login and keeps JWT in memory only after sign in", async () => {
        vi.spyOn(clientModule, "refreshAccessToken").mockResolvedValue(null);
        vi.spyOn(authService, "login").mockResolvedValue({
            access_token: "mem-jwt-token-xyz",
            refresh_token: "cookie-managed",
            token_type: "bearer",
            expires_in_seconds: 900,
            user: {
                id: "usr_1",
                email: "aarav@example.com",
                username: "aarav",
                full_name: "Aarav Rao",
                role: "user",
                is_active: true,
                is_verified: true,
                preferences: {},
                created_at: "2026-01-01T00:00:00Z",
                last_login_at: null,
            },
        });
        vi.spyOn(authService, "logout").mockResolvedValue();
        vi.spyOn(documentService, "list").mockResolvedValue({ documents: [], total: 0 });
        vi.spyOn(learningService, "listConversations").mockResolvedValue({ conversations: [], total: 0 });
        vi.spyOn(exportService, "list").mockResolvedValue({ exports: [], total: 0 });
        vi.spyOn(translationService, "recent").mockResolvedValue({ translations: [], total: 0 });
        vi.spyOn(glossaryService, "list").mockResolvedValue({ entries: [], total: 0, glossary_version: "1" });
        render(<ToastProvider>
        <AuthProvider>
          <MemoryRouter initialEntries={["/dashboard"]}>
            <AppRoutes />
          </MemoryRouter>
        </AuthProvider>
      </ToastProvider>);
        expect(await screen.findByRole("heading", { name: "Sign in" })).toBeInTheDocument();
        const user = userEvent.setup();
        await user.type(screen.getByLabelText(/email address/i), "aarav@example.com");
        await user.type(screen.getByLabelText(/^password/i), "StrongPassword!123");
        await user.click(screen.getByRole("button", { name: /sign in to workspace/i }));
        await waitFor(() => {
            expect(screen.getByText(/Welcome back/i)).toBeInTheDocument();
        });
        expect(getInMemoryAccessToken()).toBe("mem-jwt-token-xyz");
        expect(localStorage.getItem("access_token")).toBeNull();
        // Sign out clears in-memory access token and returns to /login
        await user.click(await screen.findByRole("button", { name: /sign out/i }));
        await waitFor(() => {
            expect(getInMemoryAccessToken()).toBeNull();
            expect(screen.getByRole("heading", { name: "Sign in" })).toBeInTheDocument();
        });
    });
});
