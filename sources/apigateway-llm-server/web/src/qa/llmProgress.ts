export type Attr = string | number | boolean;

const count = (v: number) => v.toLocaleString("ko-KR");
const PHASE: Record<string, (thinking: number, answer: number) => string> = {
  waiting: () => "첫 토큰 기다리는 중",
  thinking: (t) => `생각 중 · 생각 토큰 ${count(t)}`,
  answer: (t, a) => `답 쓰는 중 · 답 토큰 ${count(a)}${t ? ` (생각 토큰 ${count(t)})` : ""}`,
};

/** The central LLM call's progress line: how far it got while running, only the thinking tokens once ended. */
export function llmProgress(attrs: Record<string, Attr>, running: boolean): string | null {
  const n = (k: string) => (typeof attrs[k] === "number" ? (attrs[k] as number) : 0);
  const phase = attrs["llm.phase"];
  if (running && typeof phase === "string") return PHASE[phase]?.(n("llm.thinking_tokens"), n("llm.answer_tokens")) ?? phase;
  return n("llm.thinking_tokens") ? `생각 토큰 ${count(n("llm.thinking_tokens"))}` : null;
}
