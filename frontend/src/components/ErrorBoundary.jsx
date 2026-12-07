import React from "react";
import { ErrorBanner } from "./FeedbackPrimitives";
export class ErrorBoundary extends React.Component {
    constructor(props) {
        super(props);
        this.state = { hasError: false, message: "" };
    }
    static getDerivedStateFromError(error) {
        return { hasError: true, message: error.message || "Unexpected rendering error." };
    }
    render() {
        if (this.state.hasError) {
            return (<div className="mx-auto max-w-xl p-8">
          <ErrorBanner title="Workspace encountered an unexpected error" message={this.state.message} dismissible={false} onRetry={() => this.setState({ hasError: false, message: "" })}/>
        </div>);
        }
        return this.props.children;
    }
}
