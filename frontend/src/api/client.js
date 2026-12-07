import axios from "axios";
export class ApiClientError extends Error {
    status;
    code;
    details;
    retryAfterSeconds;
    constructor(message, options) {
        super(message);
        this.name = "ApiClientError";
        this.status = options.status;
        this.code = options.code;
        this.details = options.details ?? {};
        this.retryAfterSeconds = options.retryAfterSeconds;
    }
}
let inMemoryAccessToken = null;
let unauthorizedHandler = null;
let refreshPromise = null;
export function setInMemoryAccessToken(token) {
    inMemoryAccessToken = token;
}
export function getInMemoryAccessToken() {
    return inMemoryAccessToken;
}
export function registerUnauthorizedHandler(handler) {
    unauthorizedHandler = handler;
}
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "";
export const apiClient = axios.create({
    baseURL: API_BASE_URL,
    withCredentials: true,
    timeout: 45_000,
});
export function normalizeApiError(error) {
    if (error instanceof ApiClientError) {
        return error;
    }
    if (axios.isAxiosError(error)) {
        const axiosErr = error;
        const status = axiosErr.response?.status ?? 0;
        const data = axiosErr.response?.data;
        const retryHeader = axiosErr.response?.headers?.["retry-after"];
        const retryAfterSeconds = retryHeader ? Number.parseInt(String(retryHeader), 10) : undefined;
        if (data && typeof data === "object" && "message" in data && typeof data.message === "string") {
            return new ApiClientError(data.message, {
                status,
                code: typeof data.error_code === "string" ? data.error_code : "api_error",
                details: data.details ?? {},
                retryAfterSeconds: Number.isFinite(retryAfterSeconds) ? retryAfterSeconds : undefined,
            });
        }
        if (status === 429) {
            return new ApiClientError(retryAfterSeconds
                ? `Rate limit reached. Retry after ${retryAfterSeconds}s.`
                : "Too many requests. Please slow down and try again.", { status, code: "rate_limited", retryAfterSeconds });
        }
        return new ApiClientError(axiosErr.message || "Network request failed.", {
            status,
            code: status === 0 ? "network_error" : "http_error",
        });
    }
    if (error instanceof Error) {
        return new ApiClientError(error.message, { status: 0, code: "client_error" });
    }
    return new ApiClientError("Unexpected error occurred.", { status: 0, code: "unknown_error" });
}
async function performSingleFlightRefresh() {
    if (!refreshPromise) {
        refreshPromise = axios
            .post(`${API_BASE_URL}/api/v1/auth/refresh`, {}, { withCredentials: true, timeout: 15_000 })
            .then((res) => {
            inMemoryAccessToken = res.data.access_token;
            return res.data.access_token;
        })
            .catch(() => {
            inMemoryAccessToken = null;
            return null;
        })
            .finally(() => {
            refreshPromise = null;
        });
    }
    return refreshPromise;
}
export async function refreshAccessToken() {
    try {
        const res = await axios.post(`${API_BASE_URL}/api/v1/auth/refresh`, {}, { withCredentials: true, timeout: 15_000 });
        inMemoryAccessToken = res.data.access_token;
        return res.data;
    }
    catch {
        inMemoryAccessToken = null;
        return null;
    }
}
apiClient.interceptors.request.use((config) => {
    if (inMemoryAccessToken) {
        config.headers = config.headers ?? {};
        config.headers.Authorization = `Bearer ${inMemoryAccessToken}`;
    }
    return config;
});
apiClient.interceptors.response.use((response) => response, async (error) => {
    if (!axios.isAxiosError(error)) {
        return Promise.reject(normalizeApiError(error));
    }
    const original = error.config;
    const url = original?.url ?? "";
    const isAuthLifecycleEndpoint = url.includes("/api/v1/auth/login") ||
        url.includes("/api/v1/auth/register") ||
        url.includes("/api/v1/auth/refresh");
    if (error.response?.status === 401 &&
        original &&
        !original._retry &&
        !isAuthLifecycleEndpoint) {
        original._retry = true;
        const nextToken = await performSingleFlightRefresh();
        if (nextToken) {
            original.headers = original.headers ?? {};
            original.headers.Authorization = `Bearer ${nextToken}`;
            return apiClient(original);
        }
        unauthorizedHandler?.();
    }
    return Promise.reject(normalizeApiError(error));
});
