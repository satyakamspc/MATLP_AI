import "@testing-library/jest-dom/vitest";
class ResizeObserverMock {
    observe() { }
    unobserve() { }
    disconnect() { }
}
class IntersectionObserverMock {
    observe() { }
    unobserve() { }
    disconnect() { }
    takeRecords() {
        return [];
    }
}
if (typeof window !== "undefined") {
    window.ResizeObserver = window.ResizeObserver || ResizeObserverMock;
    window.IntersectionObserver =
        window.IntersectionObserver || IntersectionObserverMock;
    window.scrollTo = window.scrollTo || (() => { });
    if (!HTMLDialogElement.prototype.showModal) {
        HTMLDialogElement.prototype.showModal = function showModal() {
            this.setAttribute("open", "true");
        };
    }
    if (!HTMLDialogElement.prototype.close) {
        HTMLDialogElement.prototype.close = function close() {
            this.removeAttribute("open");
        };
    }
    if (!URL.createObjectURL) {
        URL.createObjectURL = () => "blob:mock-url";
    }
    if (!URL.revokeObjectURL) {
        URL.revokeObjectURL = () => { };
    }
}
