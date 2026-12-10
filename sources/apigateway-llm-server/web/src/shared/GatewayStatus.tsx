import { useEffect, useState } from "react";
import { HStack } from "@astryxdesign/core/HStack";
import { StatusDot } from "@astryxdesign/core/StatusDot";
import { Text } from "@astryxdesign/core/Text";
import { getJson } from "./api";
import { centralLlmLine, type CentralLlm } from "./centralLlm";

type Health = { status?: string; corpus_consistent?: boolean | null };
type State = { health: Health | null | "down"; corpus: string | null; llm: CentralLlm | null | "failed" };
type Dot = "success" | "warning" | "error" | "neutral";

// one word for the whole state on a phone, worst first; the data version is information, not a state
const WORST: [Dot, string][] = [["error", "응답 없음"], ["warning", "주의"], ["neutral", "확인 중"], ["success", "정상"]];

/** Sent on window when a page's request reached the central LLM (the QA answer), so the header reads it again. */
export const CENTRAL_LLM_USED = "gw:central-llm-used";

/** The gateway's state for the header, /health, the central LLM's real
 *  connection (/api/central-llm, T-145) and the place index (corpus_version).
 *  Compact (phones): one dot and one word in the top bar; the dot's name lists every item. */
export function GatewayStatus({ compact = false }: { compact?: boolean }) {
  const [state, setState] = useState<State>({ health: null, corpus: null, llm: null });
  useEffect(() => {
    let live = true;
    getJson<Health>("/health").then(
      (health) => live && setState((s) => ({ ...s, health })),
      () => live && setState((s) => ({ ...s, health: "down" })),
    );
    const readLlm = () =>
      getJson<CentralLlm>("/api/central-llm").then(
        (llm) => live && setState((s) => ({ ...s, llm })),
        () => live && setState((s) => ({ ...s, llm: "failed" })),
      );
    void readLlm();
    // a question just used the central LLM: read its state again rather than keep the one from page load
    window.addEventListener(CENTRAL_LLM_USED, readLlm);
    getJson<{ corpus_version?: string }>("/api/v1/place-index").then(
      (index) => live && setState((s) => ({ ...s, corpus: index.corpus_version ?? null })),
      () => undefined,
    );
    return () => {
      live = false;
      window.removeEventListener(CENTRAL_LLM_USED, readLlm);
    };
  }, []);
  const { health, corpus, llm } = state;
  const items: [Dot, string, string?][] = [];
  if (health === null) items.push(["neutral", "게이트웨이 확인 중"]);
  else if (health === "down" || health.status !== "ok") items.push(["error", "게이트웨이 응답 없음"]);
  else {
    items.push(["success", "게이트웨이 정상"]);
    if (llm === null) items.push(["neutral", "중앙 LLM 확인 중"]);
    else if (llm === "failed") items.push(["warning", "중앙 LLM 상태 확인 실패"]);
    else {
      const line = centralLlmLine(llm);
      items.push([line.dot, line.text, line.detail]);
    }
    if (health.corpus_consistent === false) items.push(["warning", "데이터 버전 불일치"]);
  }
  if (corpus) items.push(["neutral", `데이터 ${corpus.slice(0, 14)}`]);
  if (compact) {
    const states = items.filter(([, text]) => !text.startsWith("데이터 ")).map(([dot]) => dot);
    const [dot, word] = WORST.find(([d]) => states.includes(d)) ?? WORST[2];
    return (
      <HStack gap={1} vAlign="center">
        <StatusDot variant={dot} label={items.map(([, text]) => text).join(" · ")} tooltip={items.map(([, text]) => text).join(" · ")} />
        <Text type="supporting">{word}</Text>
      </HStack>
    );
  }
  return (
    <HStack gap={3} vAlign="center" wrap="wrap">
      {items.map(([dot, text, detail]) => (
        <HStack key={text} gap={1} vAlign="center">
          <StatusDot variant={dot} label={detail ? `${text} (${detail})` : text} tooltip={detail || undefined} />
          <Text type="supporting">{text}</Text>
        </HStack>
      ))}
    </HStack>
  );
}
