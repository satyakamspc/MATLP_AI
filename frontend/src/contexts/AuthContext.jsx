import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { registerUnauthorizedHandler, refreshAccessToken, setInMemoryAccessToken, } from "../api/client";
import { authService } from "../api/services";
const AuthContext = createContext(null);
function applyColorSchemeToDocument(scheme) {
    if (typeof document === "undefined")
        return;
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) {
        meta.setAttribute("content", scheme);
    }
    try {
        localStorage.setItem("matlp-color-scheme", scheme);
    }
    catch {
        // Ignore storage errors in restricted contexts
    }
}
export function AuthProvider({ children }) {
    const [user, setUser] = useState(null);
    const [isLoading, setIsLoading] = useState(true);
    // Incremented on login/logout/account switch so child views cleanly reset cached user state
    const [sessionRevision, setSessionRevision] = useState(0);
    const [colorScheme, setColorSchemeState] = useState(() => {
        try {
            const saved = localStorage.getItem("matlp-color-scheme");
            if (saved === "light" || saved === "dark" || saved === "light dark") {
                return saved;
            }
        }
        catch {
            // Ignore storage error
        }
        return "light";
    });
    const setColorScheme = useCallback((scheme) => {
        setColorSchemeState(scheme);
        applyColorSchemeToDocument(scheme);
    }, []);
    const clearAuthState = useCallback(() => {
        setInMemoryAccessToken(null);
        setUser(null);
        setSessionRevision((prev) => prev + 1);
    }, []);
    useEffect(() => {
        applyColorSchemeToDocument(colorScheme);
    }, [colorScheme]);
    useEffect(() => {
        const onStorage = (event) => {
            if (event.key === "matlp-color-scheme" &&
                (event.newValue === "light" || event.newValue === "dark" || event.newValue === "light dark")) {
                setColorSchemeState(event.newValue);
                applyColorSchemeToDocument(event.newValue);
            }
        };
        window.addEventListener("storage", onStorage);
        return () => window.removeEventListener("storage", onStorage);
    }, []);
    useEffect(() => {
        registerUnauthorizedHandler(() => {
            clearAuthState();
        });
        return () => registerUnauthorizedHandler(null);
    }, [clearAuthState]);
    useEffect(() => {
        let active = true;
        (async () => {
            try {
                const refreshed = await refreshAccessToken();
                if (!active)
                    return;
                if (refreshed) {
                    setInMemoryAccessToken(refreshed.access_token);
                    setUser(refreshed.user);
                }
                else {
                    setInMemoryAccessToken(null);
                    setUser(null);
                }
            }
            finally {
                if (active)
                    setIsLoading(false);
            }
        })();
        return () => {
            active = false;
        };
    }, []);
    const login = useCallback(async (email, password) => {
        const res = await authService.login({ email, password });
        setInMemoryAccessToken(res.access_token);
        setUser(res.user);
        setSessionRevision((prev) => prev + 1);
        return res.user;
    }, []);
    const register = useCallback(async (payload) => {
        await authService.register(payload);
        return login(payload.email, payload.password);
    }, [login]);
    const logout = useCallback(async (revokeAll = false) => {
        try {
            await authService.logout(revokeAll);
        }
        catch {
            // Always wipe local in-memory session even if server session already expired
        }
        finally {
            clearAuthState();
        }
    }, [clearAuthState]);
    const refreshUser = useCallback(async () => {
        try {
            const profile = await authService.getMe();
            setUser(profile);
            return profile;
        }
        catch {
            return null;
        }
    }, []);
    const updateProfile = useCallback(async (payload) => {
        const updated = await authService.updateMe(payload);
        setUser(updated);
        return updated;
    }, []);
    return (<AuthContext.Provider value={{
            user,
            isLoading,
            isAuthenticated: Boolean(user),
            sessionRevision,
            colorScheme,
            setColorScheme,
            login,
            register,
            logout,
            refreshUser,
            updateProfile,
        }}>
      {children}
    </AuthContext.Provider>);
}
export function useAuth() {
    const ctx = useContext(AuthContext);
    if (!ctx) {
        throw new Error("useAuth must be used inside AuthProvider");
    }
    return ctx;
}
