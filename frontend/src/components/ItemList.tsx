import { useState } from "react";
import type { FilterType } from "../hooks/useKnowledgeInbox";
import type { KnowledgeItem } from "../types/api";

interface ItemListProps {
  items: KnowledgeItem[];
  total: number;
  filterType: FilterType;
  isLoading: boolean;
  deletingId: string | null;
  error: string | null;
  onFilterChange: (next: FilterType) => void;
  onDelete: (itemId: string) => Promise<void>;
}

function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function ItemList({
  items,
  total,
  filterType,
  isLoading,
  deletingId,
  error,
  onFilterChange,
  onDelete,
}: ItemListProps) {
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});

  const toggleExpand = (id: string) => {
    setExpandedIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <section className="card">
      <div className="card-header">
        <h2>
          Saved Items <span className="count-pill">{total}</span>
        </h2>
        <div className="segmented" role="tablist" aria-label="Filter saved items">
          {(["all", "note", "url"] as FilterType[]).map((kind) => (
            <button
              key={kind}
              type="button"
              role="tab"
              aria-selected={filterType === kind}
              className={filterType === kind ? "active" : ""}
              onClick={() => onFilterChange(kind)}
            >
              {kind === "all" ? "All" : kind === "note" ? "Notes" : "URLs"}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="banner banner-error" role="alert">
          {error}
        </div>
      )}

      {isLoading ? (
        <p className="muted">Loading saved items...</p>
      ) : items.length === 0 ? (
        <div className="empty-state">
          <p>No saved {filterType === "all" ? "items" : `${filterType}s`} yet.</p>
          <p className="muted small">Add a note or URL above to start building your inbox.</p>
        </div>
      ) : (
        <ul className="item-list">
          {items.map((item) => {
            const expanded = Boolean(expandedIds[item.id]);
            const canExpand = item.raw_content.length > item.content_preview.length;

            return (
              <li key={item.id} className="item-card">
                <div className="item-top">
                  <div className="item-title-row">
                    <span className={`badge badge-${item.source_type}`}>
                      {item.source_type.toUpperCase()}
                    </span>
                    <strong className="item-title">{item.title}</strong>
                  </div>
                  <button
                    type="button"
                    className="btn-ghost-danger"
                    onClick={() => void onDelete(item.id)}
                    disabled={deletingId === item.id}
                    aria-label={`Delete ${item.title}`}
                  >
                    {deletingId === item.id ? "Removing..." : "Delete"}
                  </button>
                </div>

                {item.source_url && (
                  <a
                    className="item-url"
                    href={item.source_url}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    {item.source_url}
                  </a>
                )}

                <p className="item-body">
                  {expanded ? item.raw_content : item.content_preview}
                </p>

                <div className="item-footer">
                  <span className="muted small">
                    {formatTimestamp(item.created_at)} · {item.chunk_count} chunk
                    {item.chunk_count === 1 ? "" : "s"} · {item.char_count.toLocaleString()} chars
                  </span>
                  {canExpand && (
                    <button
                      type="button"
                      className="btn-link"
                      onClick={() => toggleExpand(item.id)}
                    >
                      {expanded ? "Show less" : "Show full text"}
                    </button>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
