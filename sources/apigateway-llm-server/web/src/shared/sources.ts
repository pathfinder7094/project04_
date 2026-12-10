/** One label per evidence source type, the same on every page (ADR-015: only real retrieval or TMAP is evidence). */
export const NO_EVIDENCE = "검색되지 않음";
export const SOURCE_LABEL: Record<string, string> = { rag: "RAG 코퍼스", tmap: "TMAP", none: NO_EVIDENCE };

export function sourceLabel(type: string | null | undefined): string {
  return SOURCE_LABEL[type ?? "rag"] ?? String(type);
}
