import { FormEvent, useState } from "react";
import type { IngestPayload, KnowledgeItem, SourceType } from "../types/api";

interface IngestFormProps {
  isIngesting: boolean;
  error: string | null;
  onIngest: (payload: IngestPayload) => Promise<KnowledgeItem | null>;
}

export function IngestForm({ isIngesting, error, onIngest }: IngestFormProps) {
  const [sourceType, setSourceType] = useState<SourceType>("note");
  const [title, setTitle] = useState("");
  const [content, setContent] = useState("");
  const [url, setUrl] = useState("");
  const [localValidation, setLocalValidation] = useState<string | null>(null);
  const [lastSuccess, setLastSuccess] = useState<string | null>(null);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setLocalValidation(null);
    setLastSuccess(null);

    const trimmedTitle = title.trim() || undefined;
    let payload: IngestPayload;

    if (sourceType === "note") {
      if (!content.trim()) {
        setLocalValidation("Please enter some note text before saving.");
        return;
      }
      payload = { source_type: "note", content: content.trim(), title: trimmedTitle };
    } else {
      const trimmedUrl = url.trim();
      if (!trimmedUrl) {
        setLocalValidation("Please enter an http:// or https:// URL.");
        return;
      }
      payload = { source_type: "url", url: trimmedUrl, title: trimmedTitle };
    }

    const created = await onIngest(payload);
    if (created) {
      setTitle("");
      setContent("");
      setUrl("");
      setLastSuccess(
        `Saved "${created.title}" (${created.chunk_count} chunk${created.chunk_count === 1 ? "" : "s"}).`
      );
    }
  };

  return (
    <section className="card">
      <div className="card-header">
        <h2>Save to Inbox</h2>
        <div className="segmented" role="tablist" aria-label="Source type">
          <button
            type="button"
            role="tab"
            aria-selected={sourceType === "note"}
            className={sourceType === "note" ? "active" : ""}
            onClick={() => {
              setSourceType("note");
              setLocalValidation(null);
            }}
          >
            Note
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={sourceType === "url"}
            className={sourceType === "url" ? "active" : ""}
            onClick={() => {
              setSourceType("url");
              setLocalValidation(null);
            }}
          >
            URL
          </button>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="stack">
        <div className="field">
          <label htmlFor="ingest-title">Title (optional)</label>
          <input
            id="ingest-title"
            type="text"
            maxLength={200}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder={
              sourceType === "note"
                ? "e.g., RAG Chunking Notes"
                : "Leave blank to use page title"
            }
            disabled={isIngesting}
          />
        </div>

        {sourceType === "note" ? (
          <div className="field">
            <div className="label-row">
              <label htmlFor="ingest-content">Note Content</label>
              <span className="muted small">{content.length.toLocaleString()} chars</span>
            </div>
            <textarea
              id="ingest-content"
              rows={5}
              value={content}
              onChange={(e) => setContent(e.target.value)}
              placeholder="Paste meeting notes, research snippets, ideas, or excerpts..."
              disabled={isIngesting}
            />
          </div>
        ) : (
          <div className="field">
            <label htmlFor="ingest-url">Web Page URL</label>
            <input
              id="ingest-url"
              type="url"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://example.com/article"
              disabled={isIngesting}
            />
            <span className="muted small">
              Fetched server-side, cleaned to readable text, chunked, and embedded.
            </span>
          </div>
        )}

        {(localValidation || error) && (
          <div className="banner banner-error" role="alert">
            {localValidation || error}
          </div>
        )}

        {lastSuccess && !error && (
          <div className="banner banner-success" role="status">
            {lastSuccess}
          </div>
        )}

        <div className="actions-end">
          <button type="submit" className="btn btn-primary" disabled={isIngesting}>
            {isIngesting
              ? sourceType === "url"
                ? "Fetching & Indexing..."
                : "Indexing Note..."
              : sourceType === "url"
                ? "Fetch & Save URL"
                : "Save Note"}
          </button>
        </div>
      </form>
    </section>
  );
}
