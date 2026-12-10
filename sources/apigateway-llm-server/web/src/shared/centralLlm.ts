import { formatKst } from "./kst";

type Request = { at: string; latency_ms: number; model_version: string | null };
type Failure = Request & { kind: string; status_code: number | null };
/** GET /api/central-llm. */
export type CentralLlm = {
  configured: boolean;
  model_version: string | null;
  state: "not_configured" | "no_calls" | "ok" | "failing";
  last_success: Request | null;
  last_failure: Failure | null;
  probe: { state: "not_configured" | "connected" | "model_missing" | "unreachable"; checked_at: string | null; latency_ms: number | null; kind: string | null; status_code: number | null };
};
export type Line = { dot: "success" | "warning" | "error" | "neutral"; text: string; detail: string };

const KIND: Record<string, string> = { timeout: "시간 초과", unreachable: "연결 실패", bad_response: "응답 읽기 실패" };
const kindWord = (f: { kind: string | null; status_code: number | null }) => (f.kind === "upstream_status" ? `HTTP ${f.status_code}` : (KIND[f.kind ?? ""] ?? f.kind ?? "-"));
const seconds = (ms: number) => `${(ms / 1000).toFixed(1)}초`;
const join = (...parts: (string | false | null)[]) => parts.filter(Boolean).join(" · ");

/** The header's central LLM line: the host check (probe) first, because a host that went down while nothing was asked
 *  still shows the last successful request; then the last real request. */
export function centralLlmLine(c: CentralLlm): Line {
  const { probe, last_success: ok, last_failure: failed } = c;
  const checked = `확인 ${formatKst(probe.checked_at)}`;
  const lastOk = ok && `마지막 성공 ${formatKst(ok.at)}`;
  if (probe.state === "not_configured") return { dot: "warning", text: "중앙 LLM 미설정", detail: "" };
  if (probe.state === "model_missing") return { dot: "error", text: "중앙 LLM 서버 응답, 설정 모델 없음", detail: join(`설정 모델 ${c.model_version}`, checked) };
  if (probe.state === "unreachable") {
    if (probe.kind === "timeout" || probe.kind === "unreachable") return { dot: "error", text: "중앙 LLM 연결 안 됨", detail: join(checked, lastOk) };
    if (probe.kind === "upstream_status" && (probe.status_code === 404 || probe.status_code === 405)) {
      const detail = join("모델 목록 확인 미지원", checked);
      if (c.state === "ok") return { dot: "success", text: "중앙 LLM 연결됨", detail: join(detail, lastOk) };
      if (c.state === "failing" && failed) return { dot: "error", text: `중앙 LLM 응답 실패(${kindWord(failed)})`, detail: join(detail, `실패 ${formatKst(failed.at)}`, lastOk) };
      return { dot: "neutral", text: "중앙 LLM 상태 확인 불가 · 아직 요청 없음", detail };
    }
    return { dot: "error", text: `중앙 LLM 서버 응답 오류${probe.kind === "upstream_status" ? ` HTTP ${probe.status_code}` : ""}`, detail: checked };
  }
  if (c.state === "ok" && ok) return { dot: "success", text: "중앙 LLM 연결됨", detail: join(lastOk, `요청 ${seconds(ok.latency_ms)}`) };
  if (c.state === "failing" && failed) return { dot: "warning", text: "중앙 LLM 서버 응답, 마지막 요청 실패", detail: join(`${kindWord(failed)} ${formatKst(failed.at)}`, lastOk) };
  return { dot: "success", text: "중앙 LLM 연결됨 · 아직 요청 없음", detail: checked };
}
