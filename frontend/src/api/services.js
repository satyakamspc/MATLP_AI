import { apiClient } from "./client";
export const healthService = {
    async check() {
        const res = await apiClient.get("/health");
        return res.data;
    },
};
export const aiService = {
    async providerStatus() {
        const res = await apiClient.get("/api/v1/ai/providers/status");
        return res.data;
    },
    async resetCooldown(provider) {
        const res = await apiClient.post("/api/v1/ai/providers/reset-cooldown", null, {
            params: provider ? { provider } : undefined,
        });
        return res.data;
    },
};
export const authService = {
    async register(payload) {
        const res = await apiClient.post("/api/v1/auth/register", payload);
        return res.data;
    },
    async login(payload) {
        const res = await apiClient.post("/api/v1/auth/login", payload);
        return res.data;
    },
    async logout(revokeAll = false) {
        await apiClient.post("/api/v1/auth/logout", { revoke_all: revokeAll });
    },
    async getMe() {
        const res = await apiClient.get("/api/v1/auth/me");
        return res.data;
    },
    async updateMe(payload) {
        const res = await apiClient.patch("/api/v1/auth/me", payload);
        return res.data;
    },
    async changePassword(payload) {
        await apiClient.post("/api/v1/auth/change-password", payload);
    },
    async listSessions() {
        const res = await apiClient.get("/api/v1/auth/sessions");
        return res.data;
    },
    async revokeSession(sessionId) {
        await apiClient.delete(`/api/v1/auth/sessions/${sessionId}`);
    },
    async listAdminUsers() {
        const res = await apiClient.get("/api/v1/admin/users");
        return res.data;
    },
};
export const documentService = {
    async list(limit = 50, offset = 0) {
        const res = await apiClient.get("/api/v1/documents", {
            params: { limit, offset },
        });
        return res.data;
    },
    async upload(file, deduplicate = false) {
        const form = new FormData();
        form.append("file", file);
        const res = await apiClient.post("/api/v1/documents/upload", form, {
            params: { deduplicate },
            headers: { "Content-Type": "multipart/form-data" },
        });
        return res.data;
    },
    async get(documentId) {
        const res = await apiClient.get(`/api/v1/documents/${documentId}`);
        return res.data;
    },
    async getPage(documentId, pageNumber) {
        const res = await apiClient.get(`/api/v1/documents/${documentId}/pages/${pageNumber}`);
        return res.data;
    },
    async getJob(documentId) {
        const res = await apiClient.get(`/api/v1/documents/${documentId}/job`);
        return res.data;
    },
    async remove(documentId) {
        await apiClient.delete(`/api/v1/documents/${documentId}`);
    },
    async fetchAssetBlobUrl(documentId, assetId) {
        const res = await apiClient.get(`/api/v1/documents/${documentId}/assets/${assetId}`, {
            responseType: "blob",
        });
        return URL.createObjectURL(res.data);
    },
};
export const ocrService = {
    async run(documentId, payload = {}) {
        const res = await apiClient.post(`/api/v1/ocr/documents/${documentId}/run`, payload);
        return res.data;
    },
    async reviewQueue(documentId, includeResolved = false) {
        const res = await apiClient.get(`/api/v1/ocr/documents/${documentId}/review`, { params: { include_resolved: includeResolved } });
        return res.data;
    },
    async correctBlock(documentId, blockId, payload) {
        const res = await apiClient.patch(`/api/v1/ocr/documents/${documentId}/blocks/${blockId}`, payload);
        return res.data;
    },
};
export const privacyService = {
    async scan(documentId, payload = {}) {
        const res = await apiClient.post(`/api/v1/privacy/documents/${documentId}/scan`, payload);
        return res.data;
    },
    async report(documentId) {
        const res = await apiClient.get(`/api/v1/privacy/documents/${documentId}/report`);
        return res.data;
    },
    async review(documentId, decisions) {
        const res = await apiClient.post(`/api/v1/privacy/documents/${documentId}/review`, { decisions });
        return res.data;
    },
    async updateRules(documentId, payload) {
        const res = await apiClient.put(`/api/v1/privacy/documents/${documentId}/rules`, payload);
        return res.data;
    },
    async sanitize(documentId, payload = {}) {
        const res = await apiClient.post(`/api/v1/privacy/documents/${documentId}/sanitize`, payload);
        return res.data;
    },
    async history(documentId) {
        const res = await apiClient.get(`/api/v1/privacy/documents/${documentId}/sanitizations`);
        return res.data;
    },
};
export const glossaryService = {
    async list(params) {
        const res = await apiClient.get("/api/v1/glossary", { params });
        return res.data;
    },
    async create(payload) {
        const res = await apiClient.post("/api/v1/glossary", payload);
        return res.data;
    },
    async update(entryId, payload) {
        const res = await apiClient.patch(`/api/v1/glossary/${entryId}`, payload);
        return res.data;
    },
    async remove(entryId) {
        await apiClient.delete(`/api/v1/glossary/${entryId}`);
    },
    async importEntries(entries, conflictPolicy = "overwrite") {
        const res = await apiClient.post("/api/v1/glossary/import", {
            entries,
            conflict_policy: conflictPolicy,
        });
        return res.data;
    },
    async exportEntries() {
        const res = await apiClient.get("/api/v1/glossary/export");
        return res.data;
    },
    async generateFromDocument(documentId, payload) {
        const res = await apiClient.post(`/api/v1/glossary/documents/${documentId}/generate`, payload);
        return res.data;
    },
};
export const translationService = {
    async languages() {
        const res = await apiClient.get("/api/v1/translation/languages");
        return res.data;
    },
    async providerStatus() {
        const res = await apiClient.get("/api/v1/translation/providers/status");
        return res.data;
    },
    async recent(limit = 20, sort = "newest") {
        const res = await apiClient.get("/api/v1/translation/recent", {
            params: { limit, sort },
        });
        return res.data;
    },
    async getDocumentTranslations(documentId, targetLanguage, sort = "newest") {
        const res = await apiClient.get(`/api/v1/translation/documents/${documentId}`, {
            params: {
                ...(targetLanguage ? { target_language: targetLanguage } : {}),
                sort,
            },
        });
        return res.data;
    },
    async translateBlock(documentId, blockId, payload) {
        const res = await apiClient.post(`/api/v1/translation/documents/${documentId}/blocks/${blockId}`, payload);
        return res.data;
    },
    async translateSection(documentId, sectionId, payload) {
        const res = await apiClient.post(`/api/v1/translation/documents/${documentId}/sections/${sectionId}`, payload);
        return res.data;
    },
    async translateDocument(documentId, payload) {
        const res = await apiClient.post(`/api/v1/translation/documents/${documentId}`, payload);
        return res.data;
    },
    async restoreDocumentValues(documentId, targetLanguage) {
        const res = await apiClient.post(`/api/v1/translation/documents/${documentId}/restore`, targetLanguage ? { target_language: targetLanguage } : {});
        return res.data;
    },
    async getJob(documentId, jobId) {
        const res = await apiClient.get(`/api/v1/translation/documents/${documentId}/jobs/${jobId}`);
        return res.data;
    },
    async history(documentId, blockId, sort = "newest") {
        const res = await apiClient.get(`/api/v1/translation/documents/${documentId}/history`, {
            params: {
                ...(blockId ? { block_id: blockId } : {}),
                sort,
            },
        });
        return res.data;
    },
    async deleteRecord(translationId) {
        const res = await apiClient.delete(`/api/v1/translation/records/${translationId}`);
        return res.data;
    },
    async deletePage(documentId, pageNumber, targetLanguage) {
        const res = await apiClient.delete(`/api/v1/translation/documents/${documentId}/pages/${pageNumber}`, {
            params: targetLanguage ? { target_language: targetLanguage } : undefined,
        });
        return res.data;
    },
    async correctBlock(documentId, blockId, targetLanguage, payload) {
        const res = await apiClient.patch(`/api/v1/translation/documents/${documentId}/blocks/${blockId}`, payload, { params: { target_language: targetLanguage } });
        return res.data;
    },
    async reviewBlock(documentId, blockId, payload) {
        const res = await apiClient.post(`/api/v1/translation/documents/${documentId}/blocks/${blockId}/review`, payload);
        return res.data;
    },
    async qualityReview(documentId, targetLanguage, provider) {
        const res = await apiClient.post(`/api/v1/translation/documents/${documentId}/quality-review`, null, {
            params: { target_language: targetLanguage, ...(provider ? { provider } : {}) },
        });
        return res.data;
    },
};
export const ragService = {
    async index(documentId, sourceLanguage = "en") {
        const res = await apiClient.post(`/api/v1/rag/documents/${documentId}/index`, { source_language: sourceLanguage }, { timeout: 120_000 });
        return res.data;
    },
    async reindex(documentId, sourceLanguage = "en") {
        const res = await apiClient.post(`/api/v1/rag/documents/${documentId}/reindex`, { source_language: sourceLanguage });
        return res.data;
    },
    async status(documentId) {
        const res = await apiClient.get(`/api/v1/rag/documents/${documentId}/status`);
        return res.data;
    },
    async search(payload) {
        const res = await apiClient.post("/api/v1/rag/search", payload);
        return res.data;
    },
};
export const learningService = {
    async createConversation(payload) {
        const res = await apiClient.post("/api/v1/learning/conversations", payload);
        return res.data;
    },
    async listConversations() {
        const res = await apiClient.get("/api/v1/learning/conversations");
        return res.data;
    },
    async getConversation(conversationId) {
        const res = await apiClient.get(`/api/v1/learning/conversations/${conversationId}`);
        return res.data;
    },
    async deleteConversation(conversationId) {
        await apiClient.delete(`/api/v1/learning/conversations/${conversationId}`);
    },
    async sendMessage(conversationId, payload) {
        const res = await apiClient.post(`/api/v1/learning/conversations/${conversationId}/messages`, payload, { timeout: 120_000 });
        return res.data;
    },
    async getCitations(conversationId) {
        const res = await apiClient.get(`/api/v1/learning/conversations/${conversationId}/citations`);
        return res.data;
    },
    async explain(documentId, payload) {
        const res = await apiClient.post(`/api/v1/learning/documents/${documentId}/explain`, payload);
        return res.data;
    },
    async summarize(documentId, payload) {
        const res = await apiClient.post(`/api/v1/learning/documents/${documentId}/summarize`, payload);
        return res.data;
    },
    async compare(documentId, payload) {
        const res = await apiClient.post(`/api/v1/learning/documents/${documentId}/compare`, payload);
        return res.data;
    },
    async generateQuiz(documentId, payload) {
        const res = await apiClient.post(`/api/v1/learning/documents/${documentId}/quiz`, payload);
        return res.data;
    },
    async listQuizzes(documentId) {
        const res = await apiClient.get(`/api/v1/learning/documents/${documentId}/quizzes`);
        return res.data;
    },
    async quizProviderStatus() {
        const res = await apiClient.get("/api/v1/learning/quiz/providers/status");
        return res.data;
    },
    async getQuiz(documentId, quizId) {
        const res = await apiClient.get(`/api/v1/learning/documents/${documentId}/quiz/${quizId}`);
        return res.data;
    },
    async submitQuiz(documentId, quizId, answers) {
        const res = await apiClient.post(`/api/v1/learning/documents/${documentId}/quiz/${quizId}/submit`, { answers });
        return res.data;
    },
    async listQuizAttempts(documentId, quizId) {
        const res = await apiClient.get(`/api/v1/learning/documents/${documentId}/quiz/${quizId}/attempts`);
        return res.data;
    },
};
export const exportService = {
    async formats() {
        const res = await apiClient.get("/api/v1/reconstruction/formats");
        return res.data;
    },
    async list() {
        const res = await apiClient.get("/api/v1/reconstruction/exports");
        return res.data;
    },
    async create(documentId, payload) {
        const res = await apiClient.post(`/api/v1/reconstruction/documents/${documentId}/export`, payload);
        return res.data;
    },
    async getJob(jobId) {
        const res = await apiClient.get(`/api/v1/reconstruction/jobs/${jobId}`);
        return res.data;
    },
    async getReport(jobId) {
        const res = await apiClient.get(`/api/v1/reconstruction/jobs/${jobId}/report`);
        return res.data;
    },
    async download(jobId, inline = false) {
        const res = await apiClient.get(`/api/v1/reconstruction/jobs/${jobId}/download`, {
            responseType: "blob",
            ...(inline ? { params: { inline: true } } : {}),
        });
        return res.data;
    },
    async cancel(jobId) {
        const res = await apiClient.post(`/api/v1/reconstruction/jobs/${jobId}/cancel`);
        return res.data;
    },
    async remove(jobId) {
        await apiClient.delete(`/api/v1/reconstruction/jobs/${jobId}`);
    },
};
export const voiceService = {
    async languages() {
        const res = await apiClient.get("/api/v1/voice/languages");
        return res.data;
    },
    async voices(language, provider) {
        const params = {
            ...(language ? { language } : {}),
            ...(provider ? { provider } : {}),
        };
        const res = await apiClient.get("/api/v1/voice/voices", {
            params: Object.keys(params).length ? params : undefined,
        });
        return res.data;
    },
    async listTranscriptions() {
        const res = await apiClient.get("/api/v1/voice/transcriptions");
        return res.data;
    },
    async listAudio() {
        const res = await apiClient.get("/api/v1/voice/audio");
        return res.data;
    },
    async listJobs() {
        const res = await apiClient.get("/api/v1/voice/jobs");
        return res.data;
    },
    async getJob(jobId) {
        const res = await apiClient.get(`/api/v1/voice/jobs/${jobId}`);
        return res.data;
    },
    async uploadAudio(file, filename, documentId) {
        const form = new FormData();
        form.append("file", file, filename);
        if (documentId)
            form.append("document_id", documentId);
        const res = await apiClient.post("/api/v1/voice/audio/upload", form, {
            headers: { "Content-Type": "multipart/form-data" },
        });
        return res.data;
    },
    async transcribe(payload) {
        const res = await apiClient.post("/api/v1/voice/transcribe", payload);
        return res.data;
    },
    async interact(formData) {
        const res = await apiClient.post("/api/v1/voice/interact", formData, {
            headers: { "Content-Type": "multipart/form-data" },
        });
        return res.data;
    },
    async editTranscription(transcriptionId, payload) {
        const res = await apiClient.patch(`/api/v1/voice/transcriptions/${transcriptionId}`, payload);
        return res.data;
    },
    async confirmTranscription(transcriptionId, payload = {}) {
        const res = await apiClient.post(`/api/v1/voice/transcriptions/${transcriptionId}/confirm`, payload);
        return res.data;
    },
    async submitTranscription(transcriptionId, payload) {
        const res = await apiClient.post(`/api/v1/voice/transcriptions/${transcriptionId}/submit`, payload);
        return res.data;
    },
    async translateTranscription(transcriptionId, payload) {
        const res = await apiClient.post(`/api/v1/voice/transcriptions/${transcriptionId}/translate`, payload);
        return res.data;
    },
    async synthesize(payload) {
        const res = await apiClient.post("/api/v1/voice/tts/synthesize", payload);
        return res.data;
    },
    async fetchAudioBlobUrl(audioId) {
        const res = await apiClient.get(`/api/v1/voice/audio/${audioId}/download`, {
            responseType: "blob",
        });
        return URL.createObjectURL(res.data);
    },
    async deleteAudio(audioId) {
        await apiClient.delete(`/api/v1/voice/audio/${audioId}`);
    },
    async deleteTranscription(transcriptionId) {
        await apiClient.delete(`/api/v1/voice/transcriptions/${transcriptionId}`);
    },
};
