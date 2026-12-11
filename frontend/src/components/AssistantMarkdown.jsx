import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";

function normalizeMathDelimiters(value) {
  let text = String(value ?? "");
  const normalizeLatex = (formula) => formula.replace(/\\\\(?=[A-Za-z])/g, "\\");

  // Groq sometimes returns JSON-escaped LaTeX delimiters (\\(...\\)) verbatim.
  text = text
    .replace(/\\\\\[([\s\S]*?)\\\\\]/g, (_, formula) => `$$${normalizeLatex(formula.trim())}$$`)
    .replace(/\\\\\((.*?)\\\\\)/g, (_, formula) => `$${normalizeLatex(formula.trim())}$`)
    .replace(/\\\[([\s\S]*?)\\\]/g, (_, formula) => `$$${normalizeLatex(formula.trim())}$$`)
    .replace(/\\\((.*?)\\\)/g, (_, formula) => `$${normalizeLatex(formula.trim())}$`);
  return text;
}

const markdownComponents = {
  h1: ({ children }) => <h1 className="text-lg font-bold text-[var(--text-primary)]">{children}</h1>,
  h2: ({ children }) => <h2 className="text-base font-bold text-[var(--text-primary)]">{children}</h2>,
  h3: ({ children }) => <h3 className="text-sm font-semibold text-[var(--text-primary)]">{children}</h3>,
  p: ({ children }) => <p className="whitespace-pre-wrap text-sm leading-relaxed text-[var(--text-primary)]">{children}</p>,
  ul: ({ children }) => <ul className="list-disc space-y-1 pl-5 text-sm leading-relaxed text-[var(--text-primary)]">{children}</ul>,
  ol: ({ children }) => <ol className="list-decimal space-y-1 pl-5 text-sm leading-relaxed text-[var(--text-primary)]">{children}</ol>,
  li: ({ children }) => <li className="pl-1">{children}</li>,
  blockquote: ({ children }) => <blockquote className="border-l-2 border-[var(--accent-primary)] pl-3 text-[var(--text-secondary)]">{children}</blockquote>,
  pre: ({ children }) => <pre className="overflow-x-auto rounded-md bg-[var(--bg-card)] p-3 text-xs leading-relaxed text-[var(--text-primary)]">{children}</pre>,
  code: ({ className, children, ...props }) => {
    const isBlock = Boolean(className);
    return isBlock
      ? <code className={className} {...props}>{children}</code>
      : <code className="rounded bg-[var(--bg-card-elevated)] px-1 py-0.5 font-mono text-[0.9em]" {...props}>{children}</code>;
  },
  a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer noopener" className="text-[var(--accent-primary)] underline underline-offset-2">{children}</a>,
  table: ({ children }) => <div className="overflow-x-auto"><table className="min-w-full border-collapse text-left text-sm">{children}</table></div>,
  th: ({ children }) => <th className="border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1 font-semibold">{children}</th>,
  td: ({ children }) => <td className="border border-[var(--border-subtle)] px-2 py-1 align-top">{children}</td>,
};

export function AssistantMarkdown({ children }) {
  return (
    <div className="space-y-2 break-words">
      <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]} components={markdownComponents}>
        {normalizeMathDelimiters(children)}
      </ReactMarkdown>
    </div>
  );
}
