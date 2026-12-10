import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import { Collapsible } from "@astryxdesign/core/Collapsible";
import { StatusDot } from "@astryxdesign/core/StatusDot";
import { Banner } from "@astryxdesign/core/Banner";
import { Blockquote } from "@astryxdesign/core/Blockquote";
import { Button } from "@astryxdesign/core/Button";
import { Card } from "@astryxdesign/core/Card";
import { Heading } from "@astryxdesign/core/Heading";
import { HStack } from "@astryxdesign/core/HStack";
import { List, ListItem } from "@astryxdesign/core/List";
import { NumberInput } from "@astryxdesign/core/NumberInput";
import { Selector } from "@astryxdesign/core/Selector";
import { proportional, Table } from "@astryxdesign/core/Table";
import { Text } from "@astryxdesign/core/Text";
import { TextArea } from "@astryxdesign/core/TextArea";
import { VStack } from "@astryxdesign/core/VStack";
import { getJson, postJson, type ErrorBody } from "../shared/api";
import { CENTRAL_LLM_USED } from "../shared/GatewayStatus";
import { DOMAIN_LABEL, named } from "../shared/labels";
import { PageHeader } from "../shared/PageHeader";
import { Progress } from "./Progress";
import { NO_EVIDENCE, sourceLabel } from "../shared/sources";

type Citation = { doc_id: string; title_or_file: string; page_or_row: string; dataset_source: string; source_type?: string; excerpt?: string; truncated?: boolean };
type Answer = {
  retrieval_status?: "found" | "found_after_retry" | "no_evidence";
  answer_summary: string;
  action_steps: string[];
  key_conditions: string[];
  evidence_quote: string;
  citations: Citation[];
  model_version: string;
  corpus_version?: string | null;
  evidence_links?: Links;
  trace_id: string;
  latency_ms: number;
};
// which citations (1-based) back each line, computed by the gateway (GLOSSARY evidence_links; [] = no linked evidence)
type Links = { answer_summary: number[]; action_steps: number[][]; key_conditions: number[][]; evidence_quote: number[] };
type Outcome =
  | { kind: "idle" }
  | { kind: "pending"; traceId: string; startedAt: number }
  | { kind: "answer"; answer: Answer }
  | { kind: "refused"; status: number; body: ErrorBody }
  | { kind: "unreachable"; message: string };

const DOMAINS = [{ value: "all", label: "전체" }, ...Object.keys(DOMAIN_LABEL).map((value) => ({ value, label: named(DOMAIN_LABEL, value) }))];

const RETRIEVAL: Record<string, { tone: "success" | "warning" | "neutral"; label: string }> = {
  found: { tone: "success", label: "근거 찾음" },
  found_after_retry: { tone: "warning", label: "재검색으로 근거 찾음" },
  no_evidence: { tone: "neutral", label: NO_EVIDENCE },
};

export function QaPage() {
  const [query, setQuery] = useState("");
  const [domain, setDomain] = useState("all");
  const [topK, setTopK] = useState(3);
  const [outcome, setOutcome] = useState<Outcome>({ kind: "idle" });
  // T-145 12): the server picks examples the current corpus answers with evidence; none or a failure shows none (ADR-015)
  const [examples, setExamples] = useState<string[]>([]);
  useEffect(() => {
    let live = true;
    getJson<{ examples?: { question: string }[] }>("/api/qa/examples").then(
      (r) => live && setExamples((r.examples ?? []).map((e) => e.question)),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, []);

  async function ask(text: string) {
    const body: Record<string, unknown> = { query: text.trim(), top_k: topK || 3 };
    if (domain !== "all") body.domain_tag = domain;
    // our own Trace ID (the gateway keeps a valid one, and 32 hex digits stay the same in Langfuse), so the progress panel can read this question's trace meanwhile
    const traceId = crypto.randomUUID().replaceAll("-", "");
    setOutcome({ kind: "pending", traceId, startedAt: Date.now() });
    try {
      const reply = await postJson<Answer>("/api/v1/qa", body, { "X-Trace-Id": traceId });
      setOutcome(reply.ok ? { kind: "answer", answer: reply.data } : { kind: "refused", status: reply.status, body: reply.data });
    } catch (err) {
      setOutcome({ kind: "unreachable", message: err instanceof Error ? err.message : String(err) });
    }
    window.dispatchEvent(new Event(CENTRAL_LLM_USED));
  }
  const submit = (event: FormEvent) => {
    event.preventDefault();
    void ask(query);
  };

  const pending = outcome.kind === "pending";
  const form = (
    <Card>
      <form onSubmit={submit}>
        <VStack gap={3}>
          <TextArea label="비식별 질문" value={query} onChange={setQuery} isRequired rows={3} maxLength={2000} placeholder="개인정보 없이 문서에 물을 내용을 적으세요." />
          {examples.length > 0 && (
          <VStack gap={1}>
            <Text type="supporting" id="qa-examples">예시 질문 (지금 데이터에서 근거가 검색되는 것만)</Text>
            <HStack gap={2} wrap="wrap" role="group" aria-labelledby="qa-examples">
              {examples.map((example) => (
                <Button
                  key={example}
                  size="sm"
                  label={example}
                  isDisabled={pending}
                  onClick={() => {
                    setQuery(example);
                    void ask(example);
                  }}
                />
              ))}
            </HStack>
          </VStack>
          )}
          <Collapsible trigger={<Text>고급 설정</Text>} defaultIsOpen={false}>
            <HStack gap={3} vAlign="end" wrap="wrap">
              <Selector label="도메인" options={DOMAINS} value={domain} onChange={(v) => setDomain(v ?? "all")} />
              <NumberInput label="검색 지문 수 (top_k)" value={topK} onChange={setTopK} min={1} max={10} />
            </HStack>
          </Collapsible>
          <Button type="submit" variant="primary" label="질문하기" isLoading={pending} />
        </VStack>
      </form>
    </Card>
  );
  return (
    <VStack gap={6}>
      <PageHeader title="문서 QA" description="비식별 질문을 중앙 RAG 검색과 Qwen3-14B로 답하고, 쓴 근거 지문과 출처를 함께 보여 줍니다." />
      {form}
      <Result outcome={outcome} />
    </VStack>
  );
}

function Result({ outcome }: { outcome: Outcome }) {
  switch (outcome.kind) {
    case "idle":
      return <Outline note="질문을 입력하거나 예시 질문을 고르세요." />;
    case "pending":
      return <Progress traceId={outcome.traceId} startedAt={outcome.startedAt} />;
    case "unreachable":
      return <Banner status="error" title={`오류: ${outcome.message}`} description="게이트웨이에 연결하지 못했습니다." />;
    case "refused":
      return <Refusal status={outcome.status} body={outcome.body} />;
    case "answer":
      return (
        <VStack gap={6}>
          <AnswerView answer={outcome.answer} />
          <Progress traceId={outcome.answer.trace_id} startedAt={0} doneMs={outcome.answer.latency_ms} />
        </VStack>
      );
  }
}

// the parts of an answer, in the order AnswerView shows them
const PARTS: [string, string][] = [
  ["답변 요약", "질문에 대한 결론 한두 문장"],
  ["행동 단계", "해야 할 일을 순서대로"],
  ["핵심 조건", "그 답이 맞으려면 갖춰야 할 조건"],
  ["근거 인용", "검색한 원문에서 그대로 옮긴 문장"],
  ["출처", "답에 쓴 문서와 지문"],
];

/** Before an answer: what it will hold, in the frame it will arrive in, so the right column is never blank. */
function Outline({ note }: { note: string }) {
  return (
    <Card role="region" aria-label="답은 이렇게 나옵니다">
      <VStack gap={3}>
        <Heading level={2}>답은 이렇게 나옵니다</Heading>
        <Text>{note}</Text>
        <List listStyle="decimal">
          {PARTS.map(([name, about]) => (
            <ListItem key={name} label={`${name}: ${about}`} />
          ))}
        </List>
      </VStack>
    </Card>
  );
}

function Refusal({ status, body }: { status: number; body: ErrorBody }) {
  const what = status === 422 ? "입력 검증 오류 (허용되지 않은 필드 또는 값)" : `중앙 LLM 호출 실패: ${body.error ?? status}`;
  return (
    <Banner status="error" title={`오류 ${status}`} description={what} collapsible={false}>
      <VStack gap={1}>
        {body.detail ? <Text type="code">{JSON.stringify(body.detail)}</Text> : null}
        {body.trace_id ? <Text type="supporting">trace_id: {body.trace_id}</Text> : null}
      </VStack>
    </Banner>
  );
}

function AnswerView({ answer }: { answer: Answer }) {
  const [shown, setShown] = useState<number | null>(null); // the citation a chip pointed at, marked in the source list
  const links = answer.evidence_links;
  const chips = (numbers: number[] | undefined) => <Chips numbers={numbers ?? []} citations={answer.citations} onPick={setShown} />;
  const status = answer.retrieval_status ? RETRIEVAL[answer.retrieval_status] : null;
  return (
    <VStack gap={3}>
      <HStack gap={3} vAlign="center" wrap="wrap">
        {status ? (
          <HStack gap={1} vAlign="center">
            <StatusDot variant={status.tone} label={status.label} />
            <Text weight="medium">{status.label}</Text>
          </HStack>
        ) : null}
        <Text type="supporting" hasTabularNumbers>{`지문 ${answer.citations.length}개 · 응답 ${(answer.latency_ms / 1000).toFixed(1)}초`}</Text>
        <Text type="supporting">모델 {answer.model_version}</Text>
      </HStack>
      {answer.retrieval_status === "no_evidence" ? (
        // T-145 7): no answer to show (ADR-015), so the notice takes the answer's place and says what to do next
        <Banner status="warning" title={NO_EVIDENCE} description="질문에 맞는 근거 문서를 찾지 못해 답을 만들지 않았습니다. 질문을 바꿔 다시 시도하세요." collapsible={false} />
      ) : (
        <>
          {answer.retrieval_status === "found_after_retry" ? (
            <Banner status="info" title="재검색으로 찾은 근거" description="1차 검색에 근거가 없어 질의 재작성 또는 TMAP 검색으로 찾았습니다." />
          ) : null}
          <Card>
            <VStack gap={3}>
              <VStack gap={1}>
                <Heading level={2}>답변 요약</Heading>
                <HStack gap={2} vAlign="center" wrap="wrap">
                  <Text type="large">{answer.answer_summary}</Text>
                  {chips(links?.answer_summary)}
                </HStack>
              </VStack>
              <Lines title="행동 단계" items={answer.action_steps} links={links?.action_steps} chips={chips} ordered />
              <Lines title="핵심 조건" items={answer.key_conditions} links={links?.key_conditions} chips={chips} />
              <VStack gap={1}>
                <Heading level={3}>근거 인용</Heading>
                {answer.evidence_quote ? (
                  <VStack gap={1}>
                    <Blockquote>{answer.evidence_quote}</Blockquote>
                    {chips(links?.evidence_quote)}
                  </VStack>
                ) : (
                  <Text type="supporting">없음</Text>
                )}
              </VStack>
            </VStack>
          </Card>
          <Card>
            <VStack gap={2}>
              <Heading level={2}>출처</Heading>
              {answer.citations.length ? <Citations rows={answer.citations} shown={shown} /> : <Text type="supporting">근거 출처 없음</Text>}
            </VStack>
          </Card>
        </>
      )}
      <Text type="supporting">{`trace_id ${answer.trace_id}${answer.corpus_version ? ` · 코퍼스 ${answer.corpus_version}` : ""}`}</Text>
    </VStack>
  );
}

/** Numbered source chips after a line: hover or focus shows the passage, a click goes to it in the source list. */
function Chips({ numbers, citations, onPick }: { numbers: number[]; citations: Citation[]; onPick: (n: number) => void }) {
  const known = numbers.filter((n) => citations[n - 1]);
  if (!known.length) return null;
  return (
    <HStack gap={1} wrap="wrap">
      {known.map((n) => {
        const c = citations[n - 1];
        return (
          <Button
            key={n}
            size="sm"
            label={`[${n}]`}
            aria-label={`출처 ${n}: ${c.title_or_file}`}
            tooltip={`${c.title_or_file}${c.excerpt ? ` — ${c.excerpt.slice(0, 160)}` : ""}`}
            onClick={() => {
              onPick(n);
              document.getElementById(`cite-${n}`)?.scrollIntoView({ block: "center", behavior: "smooth" });
            }}
          />
        );
      })}
    </HStack>
  );
}

function Lines({ title, items, links, chips, ordered = false }: { title: string; items: string[]; links?: number[][]; chips: (n: number[] | undefined) => ReactNode; ordered?: boolean }) {
  return (
    <VStack gap={1}>
      <Heading level={3}>{title}</Heading>
      {items.length ? (
        <List listStyle={ordered ? "decimal" : "disc"} density="compact">
          {items.map((item, i) => (
            <ListItem key={i} label={item} endContent={chips(links?.[i])} />
          ))}
        </List>
      ) : (
        <Text type="supporting">없음</Text>
      )}
    </VStack>
  );
}

function Citations({ rows, shown }: { rows: Citation[]; shown: number | null }) {
  return (
    <Table
      data={rows.map((row, i) => ({ ...row, n: i + 1 }))}
      idKey="n"
      density="compact"
      verticalAlign="top"
      columns={[
        // T-141 Chrome U7: the source kind rides with the document, so the passage column gets the width to be read
        {
          key: "title_or_file",
          header: "문서",
          width: proportional(2),
          renderCell: (row) => (
            <VStack gap={0.5} id={`cite-${row.n}`}>
              <Text weight={row.n === shown ? "bold" : undefined} color={row.n === shown ? "accent" : undefined}>{`[${row.n}] ${row.title_or_file}`}</Text>
              <Text type="supporting">{`${sourceLabel(row.source_type)} · ${row.doc_id} · ${row.page_or_row} · ${named(DOMAIN_LABEL, row.dataset_source)}`}</Text>
            </VStack>
          ),
        },
        {
          key: "excerpt",
          header: "쓰인 지문",
          width: proportional(3),
          renderCell: (row) => (row.excerpt ? <Text maxLines={4}>{row.truncated ? `${row.excerpt} (잘림)` : row.excerpt}</Text> : "-"),
        },
      ]}
    />
  );
}
