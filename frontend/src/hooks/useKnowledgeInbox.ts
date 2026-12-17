import { useCallback, useEffect, useState } from "react";
import { apiClient, ApiError } from "../api/client";
import type {
  HealthResponse,
  IngestPayload,
  KnowledgeItem,
  QueryResponse,
  SourceType,
} from "../types/api";

export type FilterType = SourceType | "all";

function formatError(err: unknown): string {
  if (err instanceof ApiError) {
    return err.message;
  }
  if (err instanceof Error) {
    return err.message;
  }
  return "An unexpected error occurred.";
}

export function useKnowledgeInbox() {
  const [items, setItems] = useState<KnowledgeItem[]>([]);
  const [totalItems, setTotalItems] = useState(0);
  const [filterType, setFilterType] = useState<FilterType>("all");
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const [isLoadingItems, setIsLoadingItems] = useState(true);
  const [isIngesting, setIsIngesting] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [isQuerying, setIsQuerying] = useState(false);

  const [itemsError, setItemsError] = useState<string | null>(null);
  const [ingestError, setIngestError] = useState<string | null>(null);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [queryResult, setQueryResult] = useState<QueryResponse | null>(null);

  const refreshHealth = useCallback(async () => {
    try {
      const status = await apiClient.getHealth();
      setHealth(status);
    } catch {
      setHealth(null);
    }
  }, []);

  const refreshItems = useCallback(
    async (activeFilter: FilterType = filterType) => {
      setIsLoadingItems(true);
      setItemsError(null);
      try {
        const res = await apiClient.listItems({
          limit: 50,
          sourceType: activeFilter,
        });
        setItems(res.items);
        setTotalItems(res.total);
      } catch (err) {
        setItemsError(formatError(err));
      } finally {
        setIsLoadingItems(false);
      }
    },
    [filterType]
  );

  useEffect(() => {
    void refreshItems(filterType);
    void refreshHealth();
  }, [filterType, refreshItems, refreshHealth]);

  const ingest = useCallback(
    async (payload: IngestPayload): Promise<KnowledgeItem | null> => {
      setIsIngesting(true);
      setIngestError(null);
      try {
        const created = await apiClient.ingest(payload);
        await Promise.all([refreshItems(filterType), refreshHealth()]);
        return created;
      } catch (err) {
        setIngestError(formatError(err));
        return null;
      } finally {
        setIsIngesting(false);
      }
    },
    [filterType, refreshHealth, refreshItems]
  );

  const removeItem = useCallback(
    async (itemId: string) => {
      setDeletingId(itemId);
      setItemsError(null);
      try {
        await apiClient.deleteItem(itemId);
        await Promise.all([refreshItems(filterType), refreshHealth()]);
      } catch (err) {
        setItemsError(formatError(err));
      } finally {
        setDeletingId(null);
      }
    },
    [filterType, refreshHealth, refreshItems]
  );

  const askQuestion = useCallback(async (question: string, topK = 5) => {
    setIsQuerying(true);
    setQueryError(null);
    try {
      const response = await apiClient.query(question, topK);
      setQueryResult(response);
    } catch (err) {
      setQueryError(formatError(err));
    } finally {
      setIsQuerying(false);
    }
  }, []);

  return {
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
    refreshItems,
  };
}
