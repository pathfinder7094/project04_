package com.gemma4.ondevice.ui

import com.gemma4.ondevice.ai.AppLocale
import com.gemma4.ondevice.ai.BriefingSource
import com.gemma4.ondevice.ai.Citation
import com.gemma4.ondevice.ai.RefinedTemplate
import com.gemma4.ondevice.ai.SourceType
import com.gemma4.ondevice.rag.SavedAnswer

/** The evidence modal's pages, swiped left to right: summary, steps and conditions, then one page per source. */
sealed interface EvidencePage {
    data object Summary : EvidencePage
    data object Checklist : EvidencePage
    data class Source(val number: Int, val citation: Citation) : EvidencePage
}

fun evidencePages(template: RefinedTemplate): List<EvidencePage> =
    listOf(EvidencePage.Summary, EvidencePage.Checklist) + template.citations.mapIndexed { i, c -> EvidencePage.Source(i + 1, c) }

/** Pager index of source [number] (1-based, as in `evidence_links`). */
fun pageOfSource(number: Int): Int = number + 1

/** A row at the bottom of the summary page that jumps to [page]. */
data class RelatedItem(val label: String, val page: Int)

fun relatedItems(template: RefinedTemplate, labels: EvidenceLabels): List<RelatedItem> =
    listOf(RelatedItem(labels.stepCount(template.actionSteps.size, template.keyConditions.size), 1)) +
        template.citations.mapIndexed { i, c -> RelatedItem("${labels.source(i + 1)} · ${c.titleOrFile}", pageOfSource(i + 1)) }

/**
 * The summary page's first line. An answer line shows its link chips, or "no linked source" when none was found. An
 * evidence-only answer (ADR-045 ⑥) has no summary, so its line is the notice alone: it is not an answer line and has no links.
 */
sealed interface SummaryLine {
    val text: String
    data class Answer(override val text: String, val links: List<Int>?) : SummaryLine
    data class Notice(override val text: String) : SummaryLine
}

fun summaryLine(answer: SavedAnswer, labels: EvidenceLabels): SummaryLine =
    if (answer.evidenceOnly) SummaryLine.Notice(labels.evidenceOnly) else SummaryLine.Answer(answer.template.answerSummary, answer.template.evidenceLinks?.answerSummary)

/** Where a source came from, in words a passenger reads: RAG or TMAP (ADR-015), dataset, document, and place in it. */
fun readableSource(citation: Citation, labels: EvidenceLabels): String {
    val tmap = citation.sourceType == SourceType.TMAP
    val dataset = if (tmap) labels.tmapDataset else labels.datasets.entries.firstOrNull { citation.datasetSource.contains(it.key, ignoreCase = true) }?.value ?: citation.datasetSource
    val position = citation.pageOrRow.takeIf { it.isNotBlank() }?.let { labels.position(it, citation.datasetSource.contains("korag", ignoreCase = true)) }
    return listOfNotNull(if (tmap) labels.tmap else labels.rag, dataset, citation.titleOrFile, position).joinToString(" · ")
}

/** Where [quote] sits in [excerpt], ignoring differences in spacing and markdown marks; null when the excerpt does not contain it. */
fun quoteRange(excerpt: String, quote: String): IntRange? {
    val words = quote.split(MARKUP_GAP).filter(String::isNotEmpty).ifEmpty { return null }
    return Regex(words.joinToString(MARKUP_GAP.pattern, transform = Regex::escape)).find(excerpt)?.range
}

/** A stretch of shown text: [bold] came from a `**` pair, [marked] is part of the evidence quote. */
data class Run(val text: String, val bold: Boolean, val marked: Boolean)

data class TableRow(val cells: List<List<Run>>, val header: Boolean, val marked: Boolean)

/** A source passage as the page draws it, top to bottom. */
sealed interface PassageBlock {
    data class Heading(val runs: List<Run>) : PassageBlock
    data class Prose(val runs: List<Run>) : PassageBlock
    data class Table(val rows: List<TableRow>) : PassageBlock
}

/**
 * FinDartBench filings keep their markdown (`###` headings, `**` bold, `|` tables), and the page draws it. Only the
 * display changes: the stored `excerpt` stays as the gateway sent it. A table row is marked as a whole, either because
 * the [quote] runs into it or, when the central LLM picked cells out of rows, because it holds two of the quoted cells.
 */
fun passageBlocks(excerpt: String, quote: String): List<PassageBlock> {
    val lines = excerpt.split('\n')
    // Table rules are not text: blanked in place, so offsets stay, and dropped from a quote that copied one.
    val quoted = quoteRange(
        lines.joinToString("\n") { if (TABLE_RULE.matches(it)) " ".repeat(it.length) else it },
        quote.lines().filterNot(TABLE_RULE::matches).joinToString("\n"),
    )
    val picked = if (quoted != null) emptySet() else quote.split('|').map(String::trim).filter { it.length > 1 }.toSet()

    val blocks = mutableListOf<PassageBlock>()
    var open = false // whether the next line may join the last block
    var offset = 0
    for (line in lines) {
        val last = blocks.lastOrNull().takeIf { open }
        open = true
        val heading = HEADING.find(line)
        when {
            line.isBlank() -> open = false
            line.trimStart().startsWith("|") -> {
                val rows = (last as? PassageBlock.Table)?.rows.orEmpty()
                val row = if (rows.size == 1 && TABLE_RULE.matches(line)) {
                    rows.single().copy(header = true)
                } else {
                    val cells = cellSpans(line).map { runs(line, offset, it, quoted) }
                    val inQuote = quoted != null && quoted.first < offset + line.length && quoted.last >= offset
                    TableRow(cells, header = false, marked = inQuote || cells.map { cell -> cell.joinToString("") { it.text } }.toSet().count { it in picked } >= 2)
                }
                val table = PassageBlock.Table(if (row.header) listOf(row) else rows + row)
                if (last is PassageBlock.Table) blocks[blocks.lastIndex] = table else blocks += table
            }
            heading != null -> {
                blocks += PassageBlock.Heading(runs(line, offset, heading.range.last + 1 until line.trimEnd().length, quoted))
                open = false
            }
            else -> {
                val runs = runs(line, offset, 0 until line.trimEnd().length, quoted)
                if (last is PassageBlock.Prose) {
                    blocks[blocks.lastIndex] = PassageBlock.Prose(last.runs + Run("\n", bold = false, marked = false) + runs)
                } else {
                    blocks += PassageBlock.Prose(runs)
                }
            }
        }
        offset += line.length + 1
    }
    return blocks
}

private val MARKUP_GAP = Regex("""[\s|·*#]+""")
private val TABLE_RULE = Regex("""^\s*\|[\s|:-]*-[\s|:-]*$""")
private val HEADING = Regex("""^\s*#{1,6}\s+""")

/** A `**` pair around words, within one line or cell: a lone `**`, as in the footnote mark `(**)`, stays as written. */
private val BOLD = Regex("""\*\*(?!\s).+?(?<!\s)\*\*""")

/** The trimmed span of each cell between the pipes of a table line; text after the last pipe is a cut-off cell. */
private fun cellSpans(line: String): List<IntRange> {
    val pipes = line.indices.filter { line[it] == '|' }
    val ends = pipes.drop(1) + listOfNotNull(line.length.takeIf { line.substring(pipes.last() + 1).isNotBlank() })
    return ends.mapIndexed { i, end ->
        var from = pipes[i] + 1
        var to = end
        while (from < to && line[from].isWhitespace()) from++
        while (to > from && line[to - 1].isWhitespace()) to--
        from until to
    }
}

/** [span] of [line] as runs; [offset] is where the line starts in the excerpt that [quoted] points into. */
private fun runs(line: String, offset: Int, span: IntRange, quoted: IntRange?): List<Run> {
    if (span.isEmpty()) return emptyList()
    val text = line.substring(span)
    val pairs = BOLD.findAll(text).map { it.range }.toList()
    val runs = mutableListOf<Run>()
    for (i in text.indices) {
        val pair = pairs.firstOrNull { i in it }
        if (pair != null && (i < pair.first + 2 || i > pair.last - 2)) continue
        val bold = pair != null
        val marked = quoted != null && offset + span.first + i in quoted
        val last = runs.lastOrNull()
        if (last != null && last.bold == bold && last.marked == marked) {
            runs[runs.lastIndex] = last.copy(text = last.text + text[i])
        } else {
            runs += Run(text[i].toString(), bold, marked)
        }
    }
    return runs
}

data class EvidenceLabels(
    val details: String, val save: String, val saved: String, val summary: String, val checklist: String, val source: (Int) -> String, val sourceCount: (Int) -> String,
    val steps: String, val conditions: String, val stepCount: (Int, Int) -> String, val noLink: String, val noExcerpt: String,
    val truncated: String, val quote: String, val close: String, val rag: String, val tmap: String, val tmapDataset: String,
    val datasets: Map<String, String>, val position: (page: String, isPdfPage: Boolean) -> String,
    val play: String, val stop: String, val replay: String, val reading: (Int, Int) -> String, val idle: String,
    val archive: String, val archiveEmpty: String, val delete: String, val dataVersion: String,
    val linkHint: String, val related: String, val ready: String, val backToDestination: String, val evidenceOnly: String,
    val ask: String, val askHint: String, val notFound: String, val tableMore: String, val briefingSource: (BriefingSource) -> String,
)

fun evidenceLabels(locale: AppLocale): EvidenceLabels = if (locale == AppLocale.EN) EN else KO

private val KO = EvidenceLabels(
    details = "자세히 보기", save = "보관", saved = "보관됨", summary = "요약", checklist = "단계·조건", source = { "근거 $it" }, sourceCount = { "근거 ${it}건" },
    steps = "해야 할 일", conditions = "핵심 조건", stepCount = { s, c -> "단계 ${s}건 · 조건 ${c}건" }, noLink = "연결 근거 없음", noExcerpt = "원문 미제공",
    truncated = "일부만 사용됨", quote = "근거 인용", close = "닫기", rag = "RAG 코퍼스", tmap = "TMAP", tmapDataset = "TMAP 장소 정보",
    datasets = mapOf("finance-legal-mrc" to "금융·법률 문서 (finance-legal-mrc)", "korag" to "법령 해석 사례 (KoRAG)", "findart" to "기업 공시 (FinDartBench)"),
    position = { p, pdf -> if (pdf) "PDF ${p}쪽" else "위치 $p" },
    play = "재생", stop = "정지", replay = "다시 듣기", reading = { i, n -> "읽는 중 $i/$n" }, idle = "음성 대기",
    archive = "보관함", archiveEmpty = "보관한 답변이 없어요", delete = "삭제", dataVersion = "데이터 버전",
    // Line links are an overlap heuristic (DQ-012, precision 0.52), so they are hints, not proof.
    linkHint = "출처 힌트", related = "혹시 이런 정보가 궁금하신가요?", ready = "답 준비됨", backToDestination = "목적지 질문",
    evidenceOnly = "이 답은 업종 일반 근거로 쓴 것이라 근거 원문만 보여 드려요",
    ask = "질문", askHint = "후속 질문 (예: 주차는 어디에 해?)", notFound = "검색되지 않음", tableMore = "↔ 표를 옆으로 밀면 더 보여요",
    briefingSource = { when (it) { BriefingSource.ON_DEVICE_LLM -> "Gemma 4 E2B 생성"; BriefingSource.CACHE -> "캐시 HIT"; BriefingSource.RULE_FALLBACK -> "규칙 폴백" } },
)

private val EN = EvidenceLabels(
    details = "Details", save = "Save", saved = "Saved", summary = "Summary", checklist = "Steps", source = { "Source $it" }, sourceCount = { if (it == 1) "1 source" else "$it sources" },
    steps = "To do", conditions = "Key conditions", stepCount = { s, c -> "$s ${if (s == 1) "step" else "steps"} · $c ${if (c == 1) "condition" else "conditions"}" }, noLink = "No linked source", noExcerpt = "Source text not provided",
    truncated = "Only part was used", quote = "Quoted evidence", close = "Close", rag = "RAG corpus", tmap = "TMAP", tmapDataset = "TMAP place info",
    datasets = mapOf("finance-legal-mrc" to "Finance & legal documents (finance-legal-mrc)", "korag" to "Statute interpretations (KoRAG)", "findart" to "Corporate filings (FinDartBench)"),
    position = { p, pdf -> if (pdf) "PDF p. $p" else "at $p" },
    play = "Play", stop = "Stop", replay = "Play again", reading = { i, n -> "Reading $i/$n" }, idle = "Voice idle",
    archive = "Saved answers", archiveEmpty = "No saved answers yet", delete = "Delete", dataVersion = "Data version",
    linkHint = "Source hint", related = "Would you like to know about these?", ready = "Answer ready", backToDestination = "Destination questions",
    evidenceOnly = "This answer came from general sources about this kind of place, so only the sources are shown",
    ask = "Ask", askHint = "Follow-up question (e.g. Where can I park?)", notFound = "Not found", tableMore = "↔ Swipe the table to see more",
    briefingSource = { when (it) { BriefingSource.ON_DEVICE_LLM -> "Gemma 4 E2B generated"; BriefingSource.CACHE -> "Cache hit"; BriefingSource.RULE_FALLBACK -> "Rule fallback" } },
)
