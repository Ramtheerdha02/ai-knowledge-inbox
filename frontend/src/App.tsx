import { IngestForm } from "./components/IngestForm";
import { ItemList } from "./components/ItemList";
import { QueryPanel } from "./components/QueryPanel";
import { useKnowledgeInbox } from "./hooks/useKnowledgeInbox";

export function App() {
  const {
    items,
    totalItems,
    filterType,
    setFilterType,
    health,
    isLoadingItems,
    isIngesting,
    deletingId,
    isQuerying,
    itemsError,
    ingestError,
    queryError,
    queryResult,
    ingest,
    removeItem,
    askQuestion,
  } = useKnowledgeInbox();

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>AI Knowledge Inbox</h1>
          <p className="muted">
            Save notes or web pages, then ask grounded questions with source citations.
          </p>
        </div>
        {health && (
          <div className="status-strip" aria-label="Backend status">
            <span className="status-dot" />
            <span>
              Embeddings: <strong>{health.embedding_provider}</strong> · LLM:{" "}
              <strong>{health.llm_provider}</strong> · {health.chunk_count} indexed chunks
            </span>
          </div>
        )}
      </header>

      <main className="layout-grid">
        <div className="left-column">
          <IngestForm
            isIngesting={isIngesting}
            error={ingestError}
            onIngest={ingest}
          />
          <ItemList
            items={items}
            total={totalItems}
            filterType={filterType}
            isLoading={isLoadingItems}
            deletingId={deletingId}
            error={itemsError}
            onFilterChange={setFilterType}
            onDelete={removeItem}
          />
        </div>

        <div className="right-column">
          <QueryPanel
            hasItems={totalItems > 0}
            isQuerying={isQuerying}
            error={queryError}
            result={queryResult}
            onAsk={askQuestion}
          />
        </div>
      </main>
    </div>
  );
}

export default App;
