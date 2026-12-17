import { FormEvent, useState } from "react";
import type { QueryResponse } from "../types/api";

interface QueryPanelProps {
  hasItems: boolean;
  isQuerying: boolean;
  error: string | null;
  result: QueryResponse | null;
  onAsk: (question: string, topK: number) => Promise<void>;
}

export function QueryPanel({
  hasItems,
  isQuerying,
  error,
  result,
  onAsk,
}: QueryPanelProps) {
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(5);
  const [localValidation, setLocalValidation] = useState<string | null>(null);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setLocalValidation(null);
    if (!question.trim()) {
      setLocalValidation("Enter a question to search your saved knowledge.");
      return;
    }
    await onAsk(question.trim(), topK);
  };

  return (
    <section className="card query-card">
      <div className="card-header">
        <h2>Ask Your Knowledge Inbox</h2>
        <div className="topk-control">
          <label htmlFor="top-k-select" className="muted small">
            Top chunks
          </label>
          <select
            id="top-k-select"
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            disabled={isQuerying}
          >
            {[3, 5, 8, 10].map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="stack">
        <div className="query-input-row">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder={
              hasItems
                ? "Ask anything across your saved notes and URLs..."
                : "Save a note or URL first, then ask a question..."
            }
            disabled={isQuerying}
            aria-label="Question"
          />
          <button type="submit" className="btn btn-primary" disabled={isQuerying}>
            {isQuerying ? "Searching..." : "Ask"}
          </button>
        </div>

        {(localValidation || error) && (
          <div className="banner banner-error" role="alert">
            {localValidation || error}
          </div>
        )}
      </form>

      {result ? (
        <div className="answer-section">
          <div className="answer-box">
            <div className="answer-header">
              <span className="answer-label">Answer</span>
              <span className="muted small">
                {result.meta.llm_provider}/{result.meta.llm_model} · {result.meta.chunks_searched}{" "}
                chunks searched · {result.meta.latency_ms} ms
              </span>
            </div>
            <p className="answer-text">{result.answer}</p>
          </div>

          <div className="citations-block">
            <h3>
              Cited Sources{" "}
              <span className="count-pill">{result.citations.length}</span>
            </h3>
            {result.citations.length === 0 ? (
              <p className="muted small">No matching source snippets were retrieved.</p>
            ) : (
              <ol className="citation-list">
                {result.citations.map((c) => (
                  <li key={c.chunk_id} className="citation-card">
                    <div className="citation-top">
                      <div className="citation-title-row">
                        <span className="cite-index">[{c.citation_index}]</span>
                        <span className={`badge badge-${c.source_type}`}>
                          {c.source_type.toUpperCase()}
                        </span>
                        <strong>{c.title}</strong>
                      </div>
                      <span className="score-pill" title="Cosine similarity score">
                        {(c.score * 100).toFixed(1)}% match
                      </span>
                    </div>

                    {c.source_url && (
                      <a
                        className="item-url"
                        href={c.source_url}
                        target="_blank"
                        rel="noopener noreferrer"
                      >
                        {c.source_url}
                      </a>
                    )}

                    <blockquote className="snippet-quote">{c.snippet}</blockquote>

                    <span className="muted small">Chunk #{c.chunk_index + 1}</span>
                  </li>
                ))}
              </ol>
            )}
          </div>
        </div>
      ) : (
        <div className="empty-state">
          <p>Answers appear here with numbered citations linked to exact source snippets.</p>
        </div>
      )}
    </section>
  );
}
