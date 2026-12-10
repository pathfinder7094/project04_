package com.gemma4.ondevice.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CheckboxDefaults
import androidx.compose.material3.ScrollableTabRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.snapshots.SnapshotStateList
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.gemma4.ondevice.UtterancePlayer
import com.gemma4.ondevice.ai.RefinedTemplate
import com.gemma4.ondevice.rag.SavedAnswer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.min
import kotlinx.coroutines.launch

private val ModalBg = Color(0xFF13213D)
private val PageBg = Color(0xFF0E1B33)
private val Sky = Color(0xFF4FC3F7)
private val Mint = Color(0xFF64FFDA)
private val Amber = Color(0xFFFFC857)
private val Muted = Color(0xFF9FB0CF)
private val Line = Color(0xFF26385E)

/** Voice controls that stay on screen under the card and the modal; the player keeps reading whatever the screen does. */
@Composable
fun VoiceBar(state: UtterancePlayer.State, labels: EvidenceLabels, onPlay: () -> Unit, onStop: () -> Unit, onReplay: () -> Unit) {
    val total = state.utterances.size
    Surface(color = PageBg, shape = RoundedCornerShape(12.dp), border = BorderStroke(1.dp, Line), modifier = Modifier.fillMaxWidth()) {
        Row(Modifier.padding(horizontal = 10.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(if (state.speaking) labels.reading(min(state.next + 1, total), total) else labels.idle, color = if (state.speaking) Mint else Muted, fontSize = 12.sp, modifier = Modifier.weight(1f))
            TextButton(onClick = onPlay, enabled = !state.speaking && total > 0) { Text("▶ ${labels.play}") }
            TextButton(onClick = onStop, enabled = state.speaking) { Text("■ ${labels.stop}") }
            TextButton(onClick = onReplay, enabled = total > 0) { Text("↻ ${labels.replay}") }
        }
    }
}

/**
 * `evidence_modal` (ADR-018): near full height, swiped summary → steps and conditions → source 1..n, with tabs on top,
 * dots below and the voice bar at the bottom. No lock while driving: the user may be a taxi passenger.
 */
@Composable
fun EvidenceModal(
    answer: SavedAnswer, labels: EvidenceLabels, voice: UtterancePlayer.State, saved: Boolean,
    onSave: () -> Unit, onPlay: () -> Unit, onStop: () -> Unit, onReplay: () -> Unit, onDismiss: () -> Unit,
) {
    val template = answer.template
    val pages = remember(template) { evidencePages(template) }
    val pager = rememberPagerState { pages.size }
    val scope = rememberCoroutineScope()
    val goTo: (Int) -> Unit = { page -> scope.launch { pager.animateScrollToPage(page) } }
    val done = remember(answer.id) { mutableStateListOf(*Array(template.actionSteps.size) { false }) }

    Dialog(onDismissRequest = onDismiss, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Surface(color = ModalBg, shape = RoundedCornerShape(20.dp), border = BorderStroke(1.dp, Sky.copy(alpha = 0.5f)), modifier = Modifier.fillMaxWidth(0.96f).fillMaxHeight(0.94f)) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(answer.question, color = Color.White, fontWeight = FontWeight.SemiBold, maxLines = 2, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
                    TextButton(onClick = onSave, enabled = !saved) { Text(if (saved) labels.saved else labels.save) }
                    TextButton(onClick = onDismiss) { Text(labels.close, color = Muted) }
                }
                ScrollableTabRow(selectedTabIndex = pager.currentPage, edgePadding = 0.dp, containerColor = Color.Transparent, contentColor = Sky) {
                    pages.forEachIndexed { i, page ->
                        Tab(selected = pager.currentPage == i, onClick = { goTo(i) }, text = { Text(pageTitle(page, labels)) })
                    }
                }
                HorizontalPager(state = pager, modifier = Modifier.weight(1f).fillMaxWidth()) { i ->
                    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(4.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        when (val page = pages[i]) {
                            EvidencePage.Summary -> SummaryPage(answer, labels, goTo)
                            EvidencePage.Checklist -> ChecklistPage(template, labels, done, goTo)
                            is EvidencePage.Source -> SourcePage(page, template, labels)
                        }
                    }
                }
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center) {
                    pages.indices.forEach { i ->
                        Box(Modifier.padding(3.dp).size(7.dp).background(if (i == pager.currentPage) Sky else Line, CircleShape))
                    }
                }
                VoiceBar(voice, labels, onPlay, onStop, onReplay)
            }
        }
    }
}

private fun pageTitle(page: EvidencePage, labels: EvidenceLabels) = when (page) {
    EvidencePage.Summary -> labels.summary
    EvidencePage.Checklist -> labels.checklist
    is EvidencePage.Source -> labels.source(page.number)
}

@Composable
private fun SummaryPage(answer: SavedAnswer, labels: EvidenceLabels, goTo: (Int) -> Unit) {
    val template = answer.template
    val links = template.evidenceLinks
    when (val line = summaryLine(answer, labels)) {
        is SummaryLine.Answer -> {
            Text(line.text, color = Color.White, fontSize = 18.sp, lineHeight = 26.sp)
            LinkChips(line.links, labels, goTo)
        }
        is SummaryLine.Notice -> Text(line.text, color = Muted, fontSize = 15.sp, lineHeight = 22.sp)
    }
    if (template.keyConditions.isNotEmpty()) {
        Heading(labels.conditions)
        template.keyConditions.forEachIndexed { i, condition ->
            Text("• $condition", color = Amber, fontSize = 14.sp)
            LinkChips(links?.keyConditions?.getOrNull(i), labels, goTo)
        }
    }
    if (template.evidenceQuote.isNotBlank()) {
        Heading(labels.quote)
        Surface(color = PageBg, shape = RoundedCornerShape(8.dp), border = BorderStroke(1.dp, Sky.copy(alpha = 0.4f))) {
            Text("“${template.evidenceQuote}”", color = Color.White, fontStyle = FontStyle.Italic, fontSize = 13.sp, modifier = Modifier.padding(10.dp))
        }
        LinkChips(links?.evidenceQuote, labels, goTo)
    }
    Text(listOfNotNull(answer.sourceLabel, answer.corpusVersion?.let { "${labels.dataVersion} $it" }, answer.traceId).joinToString(" · "), color = Muted, fontSize = 11.sp)
    Box(Modifier.fillMaxWidth().padding(vertical = 4.dp).background(Line).size(1.dp))
    relatedItems(template, labels).forEach { item ->
        Text("› ${item.label}", color = Sky, fontSize = 14.sp, modifier = Modifier.fillMaxWidth().clickable { goTo(item.page) }.padding(vertical = 6.dp))
    }
}

@Composable
private fun ChecklistPage(template: RefinedTemplate, labels: EvidenceLabels, done: SnapshotStateList<Boolean>, goTo: (Int) -> Unit) {
    val links = template.evidenceLinks
    if (template.actionSteps.isNotEmpty()) Heading(labels.steps)
    template.actionSteps.forEachIndexed { i, step ->
        Row(Modifier.fillMaxWidth().toggleable(value = done[i], role = Role.Checkbox, onValueChange = { done[i] = it }), verticalAlignment = Alignment.CenterVertically) {
            Checkbox(checked = done[i], onCheckedChange = null, colors = CheckboxDefaults.colors(checkedColor = Mint))
            Text("${i + 1}. $step", color = if (done[i]) Muted else Color.White, fontSize = 14.sp, modifier = Modifier.padding(start = 8.dp))
        }
        LinkChips(links?.actionSteps?.getOrNull(i), labels, goTo)
    }
    if (template.keyConditions.isNotEmpty()) Heading(labels.conditions)
    template.keyConditions.forEachIndexed { i, condition ->
        Text("• $condition", color = Amber, fontSize = 14.sp)
        LinkChips(links?.keyConditions?.getOrNull(i), labels, goTo)
    }
}

@Composable
private fun SourcePage(page: EvidencePage.Source, template: RefinedTemplate, labels: EvidenceLabels) {
    val citation = page.citation
    Text("${labels.source(page.number)} / ${template.citations.size}", color = Sky, fontWeight = FontWeight.SemiBold)
    Text(readableSource(citation, labels), color = Color.White, fontSize = 14.sp)
    Text(citation.docId, color = Muted, fontSize = 11.sp)
    if (citation.truncated) Badge(labels.truncated)
    val excerpt = citation.excerpt?.takeIf { it.isNotBlank() }
    if (excerpt == null) {
        Badge(labels.noExcerpt)
        return
    }
    val blocks = remember(excerpt, template.evidenceQuote) { passageBlocks(excerpt, template.evidenceQuote) }
    Surface(color = PageBg, shape = RoundedCornerShape(8.dp), modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            blocks.forEach { block ->
                when (block) {
                    is PassageBlock.Heading -> Text(annotated(block.runs), color = Sky, fontSize = 15.sp, fontWeight = FontWeight.Bold, lineHeight = 22.sp)
                    is PassageBlock.Prose -> Text(annotated(block.runs), color = Color.White, fontSize = 15.sp, lineHeight = 23.sp)
                    is PassageBlock.Table -> PassageTable(block, labels.tableMore)
                }
            }
        }
    }
}

private val QUOTE_MARK = Amber.copy(alpha = 0.35f)
private val CELL_TEXT = TextStyle(color = Color.White, fontSize = 13.sp, lineHeight = 18.sp)
private val CELL_MAX = 180.dp
private val CELL_PAD = 8.dp

private fun annotated(runs: List<Run>, markRuns: Boolean = true) = buildAnnotatedString {
    runs.forEach { run ->
        val marked = markRuns && run.marked
        val style = SpanStyle(
            background = if (marked) QUOTE_MARK else Color.Unspecified,
            fontWeight = if (marked) FontWeight.SemiBold else if (run.bold) FontWeight.Bold else null,
        )
        withStyle(style) { append(run.text) }
    }
}

/**
 * A filing table with aligned columns: each column is as wide as its longest cell, up to [CELL_MAX] where the text
 * wraps instead. A table wider than the page scrolls sideways and says so with [more]. A quoted row is marked across all its cells.
 */
@Composable
private fun PassageTable(table: PassageBlock.Table, more: String) {
    val measurer = rememberTextMeasurer()
    val density = LocalDensity.current
    fun style(row: TableRow) = if (row.header) CELL_TEXT.copy(color = Sky, fontWeight = FontWeight.SemiBold) else if (row.marked) CELL_TEXT.copy(fontWeight = FontWeight.SemiBold) else CELL_TEXT
    val widths = remember(table, density) {
        List(table.rows.maxOf { it.cells.size }) { column ->
            val longest = table.rows.maxOf { row -> row.cells.getOrNull(column)?.let { measurer.measure(annotated(it, markRuns = false), style(row)).size.width } ?: 0 }
            // One dp of slack: rounding px to dp must not wrap a text that was measured to fit.
            with(density) { longest.toDp() }.coerceAtMost(CELL_MAX) + CELL_PAD * 2 + 1.dp
        }
    }
    val scroll = rememberScrollState()
    // maxValue is Int.MAX_VALUE until the table is laid out.
    if (scroll.maxValue in 1 until Int.MAX_VALUE) Text(more, color = Muted, fontSize = 11.sp)
    Column(Modifier.horizontalScroll(scroll)) {
        table.rows.forEach { row ->
            Row(Modifier.height(IntrinsicSize.Min).background(if (row.marked) QUOTE_MARK else Color.Transparent)) {
                widths.forEachIndexed { column, width ->
                    Box(Modifier.width(width).fillMaxHeight().border(0.5.dp, Line).padding(horizontal = CELL_PAD, vertical = 5.dp)) {
                        row.cells.getOrNull(column)?.let { Text(annotated(it, markRuns = false), style = style(row)) }
                    }
                }
            }
        }
    }
}

/** `[n]` chips that open source n; null means the gateway sent no links (v2.1.0), empty means none was found. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun LinkChips(numbers: List<Int>?, labels: EvidenceLabels, goTo: (Int) -> Unit) {
    when {
        numbers == null -> Unit
        numbers.isEmpty() -> Text(labels.noLink, color = Muted, fontSize = 11.sp)
        else -> FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.Center) {
            Text(labels.linkHint, color = Muted, fontSize = 11.sp, modifier = Modifier.align(Alignment.CenterVertically))
            numbers.forEach { n ->
                Surface(color = Sky.copy(alpha = 0.18f), shape = RoundedCornerShape(6.dp), modifier = Modifier.clickable { goTo(pageOfSource(n)) }) {
                    Text("[$n]", color = Sky, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp))
                }
            }
        }
    }
}

@Composable
private fun Heading(text: String) = Text(text, color = Sky, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)

@Composable
private fun Badge(text: String) = Surface(color = Amber.copy(alpha = 0.18f), shape = RoundedCornerShape(6.dp)) {
    Text(text, color = Amber, fontSize = 12.sp, modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp))
}

/** `saved_answers` list: newest first; a tap reopens the same evidence modal, delete removes it from the device. */
@Composable
fun SavedAnswersDialog(answers: List<SavedAnswer>, labels: EvidenceLabels, onOpen: (SavedAnswer) -> Unit, onDelete: (String) -> Unit, onDismiss: () -> Unit) {
    val time = remember { SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.KOREA) }
    Dialog(onDismissRequest = onDismiss, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Surface(color = ModalBg, shape = RoundedCornerShape(20.dp), modifier = Modifier.fillMaxWidth(0.96f).fillMaxHeight(0.9f)) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("${labels.archive} (${answers.size}) 🔒", color = Color.White, fontWeight = FontWeight.Bold, fontSize = 18.sp, modifier = Modifier.weight(1f))
                    TextButton(onClick = onDismiss) { Text(labels.close, color = Muted) }
                }
                if (answers.isEmpty()) Text(labels.archiveEmpty, color = Muted)
                LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    items(answers, key = { it.id }) { answer ->
                        Surface(color = PageBg, shape = RoundedCornerShape(12.dp), border = BorderStroke(1.dp, Line), modifier = Modifier.fillMaxWidth().clickable { onOpen(answer) }) {
                            Row(Modifier.padding(10.dp), verticalAlignment = Alignment.CenterVertically) {
                                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                    Text(answer.question, color = Color.White, fontWeight = FontWeight.SemiBold, maxLines = 2, overflow = TextOverflow.Ellipsis)
                                    Text(summaryLine(answer, labels).text, color = Muted, fontSize = 13.sp, maxLines = 2, overflow = TextOverflow.Ellipsis)
                                    Text("${time.format(Date(answer.answeredAtMs))} · ${labels.sourceCount(answer.template.citations.size)} · ${answer.traceId}", color = Muted, fontSize = 11.sp)
                                }
                                TextButton(onClick = { onDelete(answer.id) }) { Text(labels.delete, color = Amber) }
                            }
                        }
                    }
                }
            }
        }
    }
}
