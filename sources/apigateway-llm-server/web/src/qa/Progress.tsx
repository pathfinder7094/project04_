// T-141 (user 2026-12-07: "which step, how long, is it thinking?"): while /api/v1/qa is open, read the trace the page
// named in X-Trace-Id. The gateway records the retrieval (and a fixed re-search) before it calls the central LLM and
// the QA call only at the end (qa/service.py), so the trace tells search from generation. Inside generation it says
// nothing yet: the central LLM call does not stream (H-T141-QASTREAM, T-154). Each step folds its result summary.
import { Fragment, useEffect, useState } from "react";
import { Collapsible } from "@astryxdesign/core/Collapsible";
import { useAnnounce } from "@astryxdesign/core/hooks";
import { Card } from "@astryxdesign/core/Card";
import { Heading } from "@astryxdesign/core/Heading";
import { HStack } from "@astryxdesign/core/HStack";
import { Link } from "@astryxdesign/core/Link";
import { StatusDot } from "@astryxdesign/core/StatusDot";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import { getJson } from "../shared/api";
import { llmProgress, type Attr } from "./llmProgress";

type Retrieval = {
  attempt?: string; query?: string; retrieval_source?: string; retrieval_fallback?: string | null; relevance_floor?: { dense?: number; bm25?: number } | null;
  below_floor?: number; chunks?: unknown[]; scores?: Record<string, number>[]; citations?: { title_or_file?: string; page_or_row?: string }[];
};
type QaCall = { model_version?: string; latency_ms?: number; llm_latency_ms?: number | null; usage?: { prompt_tokens?: number; completion_tokens?: number }; generation?: { finish_reason?: string; truncated?: boolean } | null; error?: string | null };
type Live = { langfuse_url?: string | null; rag_retrievals?: Retrieval[]; llm_calls?: { purpose?: string; output?: string | null }[]; qa_calls?: QaCall[]; spans?: { name?: string; status?: string; attributes?: Record<string, Attr> }[] };
// `live` is the running step's changing progress line; it stays out of `label`, which is announced to screen readers
type Step = { label: string; state: "done" | "active"; details: string[]; live?: string };

const POLL_MS = 2000;
const n = (v: number | undefined) => (v ?? 0).toLocaleString("ko-KR");

// what one search found, as the trace recorded it: query, floor, then each passage with its score
function searched(r: Retrieval): string[] {
  const floor = r.relevance_floor?.bm25 != null ? `하한 bm25 ${r.relevance_floor.bm25} · 하한 아래 ${r.below_floor ?? 0}개` : "";
  const dense = r.retrieval_fallback ? `dense 없음 (${r.retrieval_fallback})` : "";
  const passages = (r.chunks ?? []).map((_, i) => {
    const c = r.citations?.[i];
    const score = Object.entries(r.scores?.[i] ?? {}).map(([k, v]) => `${k} ${v.toFixed(1)}`).join(", ");
    return [`${i + 1}. ${c?.title_or_file ?? "-"}`, c?.page_or_row, score].filter(Boolean).join(" · ");
  });
  return [`질의: ${r.query ?? "-"}`, [floor, dense].filter(Boolean).join(" · "), ...(passages.length ? passages : ["하한을 넘는 지문 없음"])].filter(Boolean);
}

/** The steps the trace shows so far, the running one last, each with its result summary. */
export function stepsOf(live: Live | null): Step[] {
  const found = live?.rag_retrievals ?? [];
  const first = found.find((r) => (r.attempt ?? "initial") === "initial");
  if (!first) return [{ label: "근거 검색 중", state: "active", details: [] }];
  const steps: Step[] = [{ label: `근거 검색 끝 · 지문 ${first.chunks?.length ?? 0}개 · ${first.retrieval_source ?? "-"}`, state: "done", details: searched(first) }];
  const retried = found.find((r) => r.attempt === "rewrite");
  const rewrite = live?.llm_calls?.find((c) => c.purpose === "query_rewrite");
  if (retried) steps.push({ label: `질의 재작성 재검색 끝 · 지문 ${retried.chunks?.length ?? 0}개`, state: "done", details: searched(retried) });
  else if (rewrite) return [...steps, { label: "질의 재작성 재검색 중", state: "active", details: [`재작성 질의: ${rewrite.output ?? "(재작성 안 됨)"}`] }];
  const qa = live?.qa_calls?.[0];
  const call = live?.spans?.find((s) => s.name === "gw.central_llm");
  const progress = call ? llmProgress(call.attributes ?? {}, call.status === "running") : null;
  if (!qa) return [...steps, { label: "중앙 LLM 답 생성 중", state: "active", details: [], ...(progress ? { live: progress } : {}) }];
  const g = qa.generation;
  return [...steps, {
    label: qa.error ? `중앙 LLM 답 생성 실패 · ${qa.error}` : "중앙 LLM 답 생성 끝",
    state: "done",
    details: [
      `모델 ${qa.model_version ?? "-"} · 입력 ${n(qa.usage?.prompt_tokens)} · 출력 ${n(qa.usage?.completion_tokens)} 토큰 · 종료 ${g?.finish_reason ?? "-"}${g?.truncated ? " (잘림)" : ""}`,
      // the central LLM request's own time, once the gateway records it (T-153 6); latency_ms is the whole /qa
      ...(progress ? [progress] : []),
      ...(qa.llm_latency_ms != null ? [`중앙 LLM ${(qa.llm_latency_ms / 1000).toFixed(1)}초 (검색 포함 전체 ${((qa.latency_ms ?? 0) / 1000).toFixed(1)}초)`] : []),
    ],
  }];
}

/** While the answer is written (`doneMs` unset) it polls; once in, it reads the trace once and stays as the steps. */
export function Progress({ traceId, startedAt, doneMs }: { traceId: string; startedAt: number; doneMs?: number }) {
  const [now, setNow] = useState(startedAt);
  const [live, setLive] = useState<Live | null>(null);
  const [unread, setUnread] = useState(false);
  const announce = useAnnounce({ hasReplace: true });

  useEffect(() => {
    let stopped = false;
    const read = async () => {
      try {
        const state = await getJson<Live>(`/api/qa/progress?trace_id=${encodeURIComponent(traceId)}`);
        if (!stopped) {
          setLive(state);
          setUnread(false);
        }
      } catch {
        if (!stopped) setUnread(true); // the answer still comes; only the step display is missing
      }
    };
    void read();
    if (doneMs !== undefined) return () => void (stopped = true);
    const tick = setInterval(() => setNow(Date.now()), 1000);
    const poll = setInterval(read, POLL_MS);
    return () => {
      stopped = true;
      clearInterval(tick);
      clearInterval(poll);
    };
  }, [traceId, doneMs]);

  const steps = stepsOf(live);
  const running = steps[steps.length - 1].label;
  useEffect(() => {
    if (doneMs === undefined) announce(running);
  }, [running, announce, doneMs]);
  const title = doneMs === undefined ? "진행 상황" : "처리 단계";
  const seconds = doneMs === undefined ? `경과 ${Math.max(0, Math.floor((now - startedAt) / 1000))}초 · 보통 1~3분` : `총 ${(doneMs / 1000).toFixed(1)}초`;

  return (
    <Card role="region" aria-label={title}>
      <VStack gap={3}>
        <HStack gap={3} vAlign="center" hAlign="between" wrap="wrap">
          <Heading level={2}>{title}</Heading>
          <Text type="supporting" hasTabularNumbers>{seconds}</Text>
        </HStack>
        <VStack gap={2}>
          {steps.map((s) => {
            const head = (
              <HStack gap={2} vAlign="center">
                <StatusDot variant={s.state === "done" ? "success" : "accent"} label={s.state === "done" ? "끝" : "진행 중"} isPulsing={s.state === "active"} />
                <Text>{s.label}</Text>
              </HStack>
            );
            const shown = s.live ? <VStack gap={1}>{head}<Text type="supporting" hasTabularNumbers>{s.live}</Text></VStack> : head;
            // a finished step opens like a trace span: what it found or produced
            return s.details.length ? (
              <Collapsible key={s.label} trigger={head} defaultIsOpen={false}>
                <VStack gap={1}>
                  {s.details.map((line) => (
                    <Text key={line} type="supporting">{line}</Text>
                  ))}
                </VStack>
              </Collapsible>
            ) : (
              <Fragment key={s.label}>{shown}</Fragment>
            );
          })}
        </VStack>
        {doneMs !== undefined && live?.langfuse_url ? (
          <Link href={live.langfuse_url} target="_blank" rel="noreferrer" hasUnderline>
            {`Langfuse에서 이 질문의 Trace 보기 (${traceId}, 새 탭)`}
          </Link>
        ) : null}
        {unread ? <Text type="supporting">진행 기록을 읽지 못했습니다. 답은 그대로 기다립니다.</Text> : null}
      </VStack>
    </Card>
  );
}
