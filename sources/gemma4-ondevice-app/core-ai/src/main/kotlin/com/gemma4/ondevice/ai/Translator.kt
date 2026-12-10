package com.gemma4.ondevice.ai

import kotlinx.coroutines.CancellationException
import java.math.BigDecimal

/** [utteranceChars] is one spoken utterance at most: 70 Korean or 140 English characters take about the same time to say (ADR-036). */
enum class AppLocale(val tag: String, val englishName: String, val utteranceChars: Int) { KO("ko", "Korean", 70), EN("en", "English", 140) }

/**
 * `two_layer_output`: what a translated line is for. Layer 1 is spoken, Layer 2 is the on-screen card (steps,
 * conditions). ADR-036 keeps different entities in each, and a spoken line is asked to stay short.
 */
enum class OutputLayer { VOICE, CARD }

/** On-device translation seam (Gemma 4 E2B). Returns one slot per input line, null where a line was not translated. */
fun interface Translator {
    suspend fun translate(lines: List<String>, from: AppLocale, to: AppLocale, layer: OutputLayer): List<String?>

    companion object {
        /** No translation model loaded (prodFlip5 without a model file): every line stays in its source language. */
        val NONE = Translator { lines, _, _, _ -> List(lines.size) { null } }
    }
}

/**
 * One call per line: a batch overruns the on-device 128-token output cap (a real answer's five lines run about 900 English
 * characters). Never throws and always returns one slot per line, so callers can keep the source line on any gap.
 */
internal suspend fun Translator.translateOrKeep(lines: List<String>, from: AppLocale, to: AppLocale, layer: OutputLayer): List<String?> {
    val out = MutableList<String?>(lines.size) { null }
    for ((i, line) in lines.withIndex()) {
        out[i] = try {
            translate(listOf(line), from, to, layer).firstOrNull()?.trim()?.takeIf(String::isNotEmpty)
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            break // a broken model fails every line; one wait is enough
        }
    }
    return out
}

private val NUMBER = Regex("""(\d[\d,]*(?:\.\d+)?)\s*((?:천|만|억|조)+|k\b|K\b|million|billion|trillion)?""")
private val UNIT = mapOf(
    "천" to "1000", "k" to "1000", "K" to "1000", "만" to "10000", "억" to "100000000", "조" to "1000000000000",
    "million" to "1000000", "billion" to "1000000000", "trillion" to "1000000000000",
).mapValues { BigDecimal(it.value) }

private val MONTHS = listOf("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

/** An English month name counts as its number only before a day, so `May 31` is 5 but `May I` is not. */
private val MONTH = Regex("""\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?(?=\s*\d)""")

/** Exact values, so `877,282억` equals `87.7282 trillion` but not a rounded `87.7 trillion`; Korean units compound (2천억). */
private fun numberValues(text: String): Set<BigDecimal> =
    NUMBER.findAll(text).map { match ->
        // 제24조 is article 24 of a statute, not 24 trillion won.
        val units = if (match.range.first > 0 && text[match.range.first - 1] == '제') "" else match.groupValues[2]
        val multiplier = UNIT[units] ?: units.map { UNIT.getValue(it.toString()) }.fold(BigDecimal.ONE, BigDecimal::multiply)
        (BigDecimal(match.groupValues[1].replace(",", "")) * multiplier).stripTrailingZeros()
    }.toSet() + MONTH.findAll(text).map { BigDecimal(MONTHS.indexOf(it.groupValues[1]) + 1) }

/**
 * Institutions that appear in the three datasets, with their accepted Korean and English names.
 * shortcut: a hand-kept list; replace with the dataset-extract entity list when T-042 publishes one.
 */
internal val INSTITUTIONS = listOf(
    listOf("금융감독원", "Financial Supervisory Service", "FSS"),
    listOf("금융위원회", "Financial Services Commission", "FSC"),
    listOf("국세청", "National Tax Service", "NTS"),
    listOf("한국은행", "Bank of Korea", "BOK"),
    listOf("예금보험공사", "Korea Deposit Insurance Corporation", "KDIC"),
    listOf("법무부", "Ministry of Justice"),
    listOf("출입국외국인청", "출입국외국인관서", "출입국관리사무소", "Immigration Office", "Immigration Service"),
)

/**
 * A corpus term a passenger asks for in English (T-152): the [korean] spellings the corpus uses and the [english] ones a
 * passenger says. An en→ko query that names one has the Korean pinned in its prompt and must keep it.
 */
data class QueryTerm(val korean: List<String>, val english: List<String>) {
    private val asked = Regex(english.joinToString("|") { """\b${Regex.escape(it)}s?\b""" }, RegexOption.IGNORE_CASE)
    fun askedIn(text: String) = asked.containsMatchIn(text)
    /** Spacing is free in Korean compounds: 예금자 보호 is 예금자보호. */
    fun keptIn(text: String) = text.replace(" ", "").let { flat -> korean.any { it.replace(" ", "") in flat } }
}

/**
 * T-112 live: 'deposit protection' came back as 보증 and the search missed. Terms from the gateway's related questions
 * and live questions. shortcut: a hand-kept list; grow it from the Step 1 trace payloads (T-157) when a term is missed.
 */
internal val QUERY_TERMS = listOf(
    QueryTerm(listOf("예금자보호", "예금보호"), listOf("deposit protection", "depositor protection", "deposit insurance")),
    QueryTerm(listOf("주택연금", "내집연금"), listOf("reverse mortgage", "housing pension", "home pension")),
    QueryTerm(listOf("사업부문"), listOf("business segment", "business division")),
    QueryTerm(listOf("지속가능경영보고서"), listOf("sustainability report")),
    QueryTerm(listOf("지식재산권"), listOf("intellectual property")),
    QueryTerm(listOf("특허"), listOf("patent")),
    QueryTerm(listOf("외국인등록"), listOf("alien registration", "foreigner registration", "foreign resident registration")),
    QueryTerm(listOf("원재료"), listOf("raw material")),
)

fun termsIn(english: String): List<QueryTerm> = QUERY_TERMS.filter { it.askedIn(english) }

/** Latin acronyms inside a sentence (HMM, SK, KB); AM and PM are times, not names. */
private val ACRONYM = Regex("""(?<![A-Za-z])[A-Z][A-Z0-9&]+(?![A-Za-z])""")
private val NOT_NAMES = setOf("AM", "PM")

private fun institutionsIn(text: String): List<List<String>> {
    val flat = text.replace("·", "")
    val acronyms = ACRONYM.findAll(flat).map { it.value }.toSet()
    // An acronym name must be a whole word: "NTS" inside "documents" is not the tax service.
    return INSTITUTIONS.filter { names -> names.any { if (ACRONYM.matches(it)) it in acronyms else flat.contains(it, ignoreCase = true) } }
}

private fun acronymsIn(text: String): Set<String> =
    ACRONYM.findAll(text).map { it.value }.filter { it !in NOT_NAMES && INSTITUTIONS.none { names -> it in names } }.toSet()

/** Entities found in a source line and how many survived translation. */
data class EntityCheck(val total: Int, val preserved: Int) {
    val rate: Double get() = if (total == 0) 1.0 else preserved.toDouble() / total
    val complete: Boolean get() = preserved == total
}

/**
 * Counts the amounts, dates, institutions and acronyms of [source] that also appear in [translation]. The gate for
 * en→ko queries; ko→en lines use the source-grounded [scoreLine], which knows `1명당` → per person and statute numbers.
 */
fun entityPreservation(source: String, translation: String): EntityCheck {
    val numbers = numberValues(source)
    val keptNumbers = numberValues(translation)
    val institutions = institutionsIn(source)
    val keptInstitutions = institutionsIn(translation)
    val acronyms = acronymsIn(source)
    val keptAcronyms = acronymsIn(translation)
    return EntityCheck(
        total = numbers.size + institutions.size + acronyms.size,
        preserved = numbers.count { it in keptNumbers } + institutions.count { it in keptInstitutions } + acronyms.count { it in keptAcronyms },
    )
}

/** True when every entity of [source] survived, so the translated line is safe to show or send. */
fun preservesEntities(source: String, translation: String): Boolean = entityPreservation(source, translation).complete

/** Dev translator: PC Ollama `gemma4:e2b`, the devEmulator stand-in for the on-device model. */
class OllamaTranslator(
    private val endpoint: String,
    private val transport: JsonPost,
    private val model: String = OllamaInferenceEngine.DEFAULT_MODEL,
) : Translator {
    override suspend fun translate(lines: List<String>, from: AppLocale, to: AppLocale, layer: OutputLayer): List<String?> {
        val prompt = translationPrompt(lines, from, to, layer)
        val body = OllamaInferenceEngine.json.encodeToString(
            OllamaInferenceEngine.GenerateRequest.serializer(),
            OllamaInferenceEngine.GenerateRequest(model, prompt, options = OllamaInferenceEngine.GenerateOptions(temperature = 0.0)),
        )
        val response = OllamaInferenceEngine.json.decodeFromString(OllamaInferenceEngine.GenerateResponse.serializer(), transport.post(endpoint, body)).response
        return parseNumberedLines(response, lines.size)
    }
}

/**
 * The T-066 v1 pinned instructions as the default prompt (TRANSLATION_EVAL.md §3). A spoken line asks for sentences within
 * the target's utterance size, which the utterance chain splits further; a card line has no length limit, because
 * squeezing is what loses entities. The pin rules describe Korean sources, so only ko→en gets them.
 */
internal fun translationPrompt(lines: List<String>, from: AppLocale, to: AppLocale, layer: OutputLayer): String = buildString {
    val voice = layer == OutputLayer.VOICE
    appendLine(if (voice) "Translate each numbered ${from.englishName} line into short, natural ${to.englishName} for a driver." else "Translate each numbered ${from.englishName} line into natural ${to.englishName}.")
    appendLine(if (voice) "Keep every number's value, write times in 24-hour form like 16:00, and keep each sentence under ${to.utteranceChars} characters." else "Keep every number's value and write times in 24-hour form like 16:00.")
    if (from == AppLocale.KO && to == AppLocale.EN) {
        appendLine("Never drop or change a name, number or unit. Copy Latin names such as company codes unchanged.")
        appendLine("Write Korean amounts in full English units: 123,456억원 is 12.3456 trillion won, 3천만원 is 30 million won.")
        appendLine("Keep units next to their numbers (days, months, years, %, won, people). Write 제N조 as Article N, 제N항 as paragraph N, 제N호 as item N.")
    }
    if (from == AppLocale.EN && to == AppLocale.KO) {
        val terms = lines.flatMap(::termsIn).distinct()
        if (terms.isNotEmpty()) appendLine("Use these Korean terms: ${terms.joinToString("; ") { "${it.english.joinToString(" or ")} is ${it.korean.first()}" }}.")
    }
    appendLine("Reply with only the numbered lines, one per line.")
    lines.forEachIndexed { i, line -> appendLine("${i + 1}. ${line.replace('\n', ' ')}") }
}

/** Maps `1. ...` lines back to their slots; unnumbered, duplicate, or out-of-range lines are ignored. */
internal fun parseNumberedLines(text: String, size: Int): List<String?> {
    val slots = arrayOfNulls<String>(size)
    NUMBERED_LINE.findAll(text).forEach { match ->
        val index = match.groupValues[1].toInt() - 1
        if (index in slots.indices && slots[index] == null) slots[index] = match.groupValues[2].trim()
    }
    return slots.toList()
}

private val NUMBERED_LINE = Regex("""^\s*(\d+)[.)]\s*(.+)$""", RegexOption.MULTILINE)
