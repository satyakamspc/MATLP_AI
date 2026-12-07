import React from "react";
import { Navigate, useLocation } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";
import { LoadingState } from "./FeedbackPrimitives";
export function ProtectedRoute({ children }) {
    const { isAuthenticated, isLoading } = useAuth();
    const location = useLocation();
    if (isLoading) {
        return (<div className="mx-auto flex min-h-screen max-w-md items-center justify-center p-6">
        <LoadingState label="Restoring secure session..."/>
      </div>);
    }
    if (!isAuthenticated) {
        return <Navigate to="/login" state={{ from: location.pathname }} replace/>;
    }
    return <>{children}</>;
}
