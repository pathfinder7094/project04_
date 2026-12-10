package com.gemma4.ondevice.ai

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

/** Where a citation came from (contract v2.1.0): the RAG corpus, or a TMAP POI with `doc_id` `tmap:<poiId>`. */
@Serializable
enum class SourceType {
    @SerialName("rag") RAG,
    @SerialName("tmap") TMAP,
}

/**
 * One `citations[]` entry of `/api/v1/prefetch` and `/api/v1/qa` (OpenAPI v2.2.0). [excerpt] is the source text the
 * central LLM actually read; a v2.1.0 gateway sends none, so it stays null.
 */
@Serializable
data class Citation(
    @SerialName("doc_id") val docId: String,
    @SerialName("title_or_file") val titleOrFile: String,
    @SerialName("page_or_row") val pageOrRow: String,
    @SerialName("dataset_source") val datasetSource: String,
    @SerialName("source_type") val sourceType: SourceType = SourceType.RAG,
    val excerpt: String? = null,
    val truncated: Boolean = false,
)

/** `evidence_links` (v2.2.0): 1-based citation numbers behind each template line, computed by the gateway. Empty means no linked source. */
@Serializable
data class EvidenceLinks(
    @SerialName("answer_summary") val answerSummary: List<Int> = emptyList(),
    @SerialName("action_steps") val actionSteps: List<List<Int>> = emptyList(),
    @SerialName("key_conditions") val keyConditions: List<List<Int>> = emptyList(),
    @SerialName("evidence_quote") val evidenceQuote: List<Int> = emptyList(),
)

/**
 * Step 2 result from the central LLM, in GLOSSARY `refined_template` field order. [evidenceLinks] is null when the
 * gateway sent none (v2.1.0), which the screen shows differently from an empty link.
 */
@Serializable
data class RefinedTemplate(
    val answerSummary: String,
    val actionSteps: List<String>,
    val keyConditions: List<String>,
    val evidenceQuote: String,
    val citations: List<Citation>,
    val evidenceLinks: EvidenceLinks? = null,
)

/** Keeps [links] only if they fit this template: one list per step and condition, numbers naming a real citation. */
fun RefinedTemplate.withLinks(links: EvidenceLinks?): RefinedTemplate {
    if (links == null || links.actionSteps.size != actionSteps.size || links.keyConditions.size != keyConditions.size) return copy(evidenceLinks = null)
    val numbers = 1..citations.size
    fun List<Int>.real() = filter { it in numbers }.distinct()
    return copy(evidenceLinks = EvidenceLinks(links.answerSummary.real(), links.actionSteps.map { it.real() }, links.keyConditions.map { it.real() }, links.evidenceQuote.real()))
}

/** Layer 1 is the [utterances] spoken one after another in [locale]; Layer 2 is the full on-screen action card. */
data class TwoLayerOutput(val layer1: List<TtsText>, val layer2: RefinedTemplate, val locale: AppLocale = AppLocale.KO, val calls: List<TranslationCall> = emptyList())

/** Speaks the answer itself (ADR-018: answer_summary first, as a chain when long); Layer 2 keeps everything. */
fun RefinedTemplate.toTwoLayer(locale: AppLocale = AppLocale.KO): TwoLayerOutput = TwoLayerOutput(toUtterances(answerSummary, locale), this, locale)

/**
 * Step 3 localization for the profile language. The server answers in Korean (OpenAPI v2.0.0); for an `en` profile the
 * on-device model translates. The spoken summary (Layer 1) and the card lines (the summary as shown, steps, conditions)
 * are translated apart because ADR-036 keeps different entities in each: speech may drop a statute number, the card may
 * not. A line that loses an entity stays Korean, so amounts, times and deadlines are never wrong. The evidence quote and
 * citations stay verbatim because they must match the source document.
 */
/** One translation pass (MON-013, T-157): layer, start and duration, the gate's codes per line (empty = accepted), and the [source] lines with the model's [output]. */
data class TranslationCall(
    val layer: OutputLayer,
    val latencyMs: Long,
    val lines: List<Set<GateReason>>,
    val startedAtMs: Long,
    val source: List<String>,
    val output: List<String?>,
)

class TemplateLocalizer(private val translator: Translator) {
    suspend fun toTwoLayer(template: RefinedTemplate, target: AppLocale): TwoLayerOutput {
        if (target == AppLocale.KO) return template.toTwoLayer()
        val calls = mutableListOf<TranslationCall>()
        val spoken = translate(listOf(template.answerSummary), target, OutputLayer.VOICE, calls).single()
        val card = listOf(template.answerSummary) + template.actionSteps + template.keyConditions
        val shown = translate(card, target, OutputLayer.CARD, calls).mapIndexed { i, line -> line ?: card[i] }
        val steps = template.actionSteps.size
        val layer2 = template.copy(answerSummary = shown[0], actionSteps = shown.slice(1..steps), keyConditions = shown.drop(1 + steps))
        return if (spoken == null) TwoLayerOutput(toUtterances(template.answerSummary), layer2, calls = calls) else TwoLayerOutput(toUtterances(spoken, target), layer2, target, calls)
    }

    /**
     * A destination briefing (ADR-018) for the profile language. Every line is spoken, so the context and the related
     * questions follow the speech rule. If any of those lines is not translated or loses an entity (DQ-003), the whole
     * briefing stays Korean. The destination name alone may stay as written. The original questions stay the request text either way.
     */
    suspend fun destination(destination: String, template: RefinedTemplate, questions: List<String>, target: AppLocale, category: String? = null): DestinationText {
        val korean = destinationText(destination, template, questions.map { SuggestedQuestion(it, it) }, AppLocale.KO, category)
        if (target == AppLocale.KO) return korean
        // A Korean destination name is translated too (T-112 live); if it loses an entity only the name stays as written.
        val name = destination.takeIf { hangulRatio(it) > 0.0 }
        // The promise filter reads Korean, so it runs before translation (T-191).
        val lines = listOf(withoutPromiseSentences(template.answerSummary)).filter(String::isNotBlank) + questions
        val calls = mutableListOf<TranslationCall>()
        val all = translate(listOfNotNull(name) + lines, target, OutputLayer.VOICE, calls)
        val shownName = (if (name != null) all.first()?.trimEnd('.', '!', '?') else null) ?: destination
        val translated = all.drop(if (name != null) 1 else 0).filterNotNull()
        if (translated.size != lines.size) return korean.copy(calls = calls)
        val context = if (lines.size > questions.size) translated.first() else template.answerSummary
        return destinationText(shownName, template.copy(answerSummary = context), questions.zip(translated.takeLast(questions.size), ::SuggestedQuestion), target, category).copy(calls = calls)
    }

    /** Korean [lines] in [target], null where the model gave nothing or the line fails the [layer] rule. */
    private suspend fun translate(lines: List<String>, target: AppLocale, layer: OutputLayer, calls: MutableList<TranslationCall>): List<String?> {
        val startedAtMs = System.currentTimeMillis()
        val started = System.nanoTime()
        val english = translator.translateOrKeep(lines, AppLocale.KO, target, layer)
        val latencyMs = (System.nanoTime() - started) / 1_000_000
        val reasons = english.mapIndexed { i, line -> scoreLine(lines[i], line).reasons(layer) }
        calls += TranslationCall(layer, latencyMs, reasons, startedAtMs, lines, english)
        return english.mapIndexed { i, line -> line.takeIf { reasons[i].isEmpty() } }
    }
}

/** What [withoutLinesNaming] left of a category-match answer (ADR-045 ⑥). */
sealed interface NamedLines {
    /** The answer without the [dropped] steps and conditions that named the destination. */
    data class Answer(val template: RefinedTemplate, val dropped: Int) : NamedLines

    /** The summary named the destination: no answer lines are left, only the evidence quote and the sources. */
    data class EvidenceOnly(val template: RefinedTemplate) : NamedLines
}

/**
 * A category answer is written from passages about that kind of place, so a line naming the destination reads as a
 * fact about it. Lines with any of [words] (case ignored, as the gateway's destination_words) are dropped with their
 * links; a named summary drops the whole answer. The quote and citations are source text and stay.
 */
fun RefinedTemplate.withoutLinesNaming(words: List<String>): NamedLines {
    fun named(line: String) = words.any { line.contains(it, ignoreCase = true) }
    if (named(answerSummary)) {
        return NamedLines.EvidenceOnly(copy(answerSummary = "", actionSteps = emptyList(), keyConditions = emptyList(), evidenceLinks = evidenceLinks?.let { EvidenceLinks(evidenceQuote = it.evidenceQuote) }))
    }
    val steps = actionSteps.indices.filterNot { named(actionSteps[it]) }
    val conditions = keyConditions.indices.filterNot { named(keyConditions[it]) }
    return NamedLines.Answer(
        copy(
            actionSteps = steps.map(actionSteps::get),
            keyConditions = conditions.map(keyConditions::get),
            evidenceLinks = evidenceLinks?.let { it.copy(actionSteps = steps.map(it.actionSteps::get), keyConditions = conditions.map(it.keyConditions::get)) },
        ),
        dropped = actionSteps.size - steps.size + keyConditions.size - conditions.size,
    )
}
