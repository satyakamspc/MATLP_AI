import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/AppShell";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { LoadingState } from "./components/FeedbackPrimitives";
import { ProtectedRoute } from "./components/ProtectedRoute";
import { AuthProvider, useAuth } from "./contexts/AuthContext";
import { ToastProvider } from "./contexts/ToastContext";
import { AssistantPage } from "./pages/AssistantPage";
import { DashboardPage } from "./pages/DashboardPage";
import { DocumentsPage } from "./pages/DocumentsPage";
import { ExportsPage } from "./pages/ExportsPage";
import { GlossaryPage } from "./pages/GlossaryPage";
import { LandingPage } from "./pages/LandingPage";
import { LoginPage } from "./pages/LoginPage";
import { PrivacyPage } from "./pages/PrivacyPage";
import { QuizzesPage } from "./pages/QuizzesPage";
import { RegisterPage } from "./pages/RegisterPage";
import { SettingsPage } from "./pages/SettingsPage";
import { TranslationsPage } from "./pages/TranslationsPage";
import { VoicePage } from "./pages/VoicePage";
function RootOrLanding() {
    const { isAuthenticated, isLoading } = useAuth();
    if (isLoading) {
        return (<div className="mx-auto flex min-h-screen max-w-md items-center justify-center p-6">
        <LoadingState label="Restoring secure session..."/>
      </div>);
    }
    if (!isAuthenticated) {
        return <LandingPage />;
    }
    return <AppShell />;
}
export function AppRoutes() {
    return (<Routes>
      <Route path="/showcase" element={<LandingPage />}/>
      <Route path="/login" element={<LoginPage />}/>
      <Route path="/register" element={<RegisterPage />}/>

      <Route path="/" element={<RootOrLanding />}>
        <Route index element={<DashboardPage />}/>
      </Route>

      <Route element={<ProtectedRoute>
            <AppShell />
          </ProtectedRoute>}>
        <Route path="/dashboard" element={<DashboardPage />}/>
        <Route path="/documents" element={<DocumentsPage />}/>
        <Route path="/documents/:documentId" element={<DocumentsPage />}/>
        <Route path="/privacy" element={<PrivacyPage />}/>
        <Route path="/documents/:documentId/privacy" element={<PrivacyPage />}/>
        <Route path="/translations" element={<TranslationsPage />}/>
        <Route path="/documents/:documentId/translations" element={<TranslationsPage />}/>
        <Route path="/glossary" element={<GlossaryPage />}/>
        <Route path="/assistant" element={<AssistantPage />}/>
        <Route path="/quizzes" element={<QuizzesPage />}/>
        <Route path="/voice" element={<VoicePage />}/>
        <Route path="/exports" element={<ExportsPage />}/>
        <Route path="/settings" element={<SettingsPage />}/>
      </Route>

      <Route path="*" element={<Navigate to="/" replace/>}/>
    </Routes>);
}
export default function App() {
    return (<ErrorBoundary>
      <ToastProvider>
        <AuthProvider>
          <BrowserRouter>
            <AppRoutes />
          </BrowserRouter>
        </AuthProvider>
      </ToastProvider>
    </ErrorBoundary>);
}
