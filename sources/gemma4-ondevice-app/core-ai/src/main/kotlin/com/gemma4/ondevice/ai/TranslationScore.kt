package com.gemma4.ondevice.ai

import java.math.BigDecimal

/**
 * Source-grounded ko→en scoring (T-066), also the runtime gate for translated lines (T-135). Entities are read from the
 * Korean line only, then looked up in the English line as whole tokens (never as substrings, the H-010 rule): `2` is not
 * found inside `2024`, `HMM` not inside `HMMA`. A unit that changes the meaning (won, %, days, people) must sit next to its
 * value, and a `1` that English folds into a word (`1명당` → per person, `1일` → daily) still counts as kept.
 */
internal sealed interface SourceEntity { val surface: String }

/** A number from the source with its unit; [MeasureUnit.NONE] means only the value must survive. */
internal data class Quantity(override val surface: String, val value: BigDecimal, val unit: MeasureUnit) : SourceEntity

/** A statute reference number (제24조, the 3 of 제24조의3, 제2항, a (1) enumerator): only its value must survive. */
internal data class StatuteRef(override val surface: String, val value: BigDecimal) : SourceEntity

/**
 * `4.25일`, the M.D일 date of Korean notices (T-112). Kept when English writes [value] as it stands, which also covers the
 * rarer duration (`평균 6.3일` → 6.3 days), or the month by name with the day as a number: `April 25th`, never `the 25th`.
 */
internal data class MonthDay(override val surface: String, val value: BigDecimal, val month: Int, val day: Int) : SourceEntity

/** `도착 3분 전`, `7일 전까지`: a span before an event. English `ago` turns it into the past. */
internal data class Before(override val surface: String) : SourceEntity

/** A Latin-script name inside the Korean line (HMM, MMT, USD). */
internal data class LatinName(override val surface: String) : SourceEntity

/** A Korean institution name from the lexicon, found when any of its English names appears. */
internal data class Institution(override val surface: String, val english: List<String>) : SourceEntity

internal enum class MeasureUnit(val words: Set<String>, val oneWords: Set<String> = emptySet()) {
    NONE(emptySet()),
    WON(setOf("won", "krw", "₩")),
    PERCENT(setOf("%", "percent", "pct")),
    DAYS(setOf("day", "days"), setOf("daily")),
    MONTHS(setOf("month", "months"), setOf("monthly")),
    YEARS(setOf("year", "years"), setOf("annual", "annually", "yearly")),
    PEOPLE(setOf("person", "persons", "people", "individual", "individuals")),
}

internal data class EntityHit(val entity: SourceEntity, val found: Boolean)

/** Why the gate refused a translated line (T-151 MON-013): a code for counting, never the text. */
enum class GateReason(val code: String) {
    EMPTY("empty"), CJK_LEFT("cjk"), QUANTITY("quantity"), STATUTE("statute"), DATE("date"), BEFORE("before"), NAME("name"), INSTITUTION("institution"),
}

internal data class LineScore(val entities: List<EntityHit>, val hangulRatio: Double, val length: Int, val translated: Boolean) {
    val lost: List<SourceEntity> get() = entities.filterNot { it.found }.map { it.entity }
    /** ADR-036: the card keeps every entity; speech may drop statute numbers but never amounts, units, names or other numbers. */
    fun accepts(layer: OutputLayer): Boolean = reasons(layer).isEmpty()

    /** Empty when [accepts]. A line the model never gave is [GateReason.EMPTY] alone, so its entities do not count twice. */
    fun reasons(layer: OutputLayer): Set<GateReason> {
        if (!translated) return setOf(GateReason.EMPTY)
        val refused = lost.filter { layer == OutputLayer.CARD || it !is StatuteRef }.map(::reasonFor)
        return (listOfNotNull(GateReason.CJK_LEFT.takeIf { hangulRatio > 0.0 }) + refused).toSet()
    }

    private fun reasonFor(entity: SourceEntity) = when (entity) {
        is Quantity -> GateReason.QUANTITY
        is StatuteRef -> GateReason.STATUTE
        is MonthDay -> GateReason.DATE
        is Before -> GateReason.BEFORE
        is LatinName -> GateReason.NAME
        is Institution -> GateReason.INSTITUTION
    }
}

internal fun scoreLine(ko: String, en: String?): LineScore {
    val entities = sourceEntities(ko)
    if (en == null) return LineScore(entities.map { EntityHit(it, false) }, 0.0, 0, translated = false)
    val english = EnglishLine(en)
    return LineScore(entities.map { EntityHit(it, english.has(it)) }, hangulRatio(en), en.length, translated = true)
}

private val RESIDUE_SCRIPTS = setOf(Character.UnicodeScript.HANGUL, Character.UnicodeScript.HAN, Character.UnicodeScript.HIRAGANA, Character.UnicodeScript.KATAKANA)

/** Share of Hangul (and other CJK script, as in `withコロナ`) among the letters of [text]: 0.0 means none left. */
internal fun hangulRatio(text: String): Double {
    val residue = text.count { Character.UnicodeScript.of(it.code) in RESIDUE_SCRIPTS }
    val latin = text.count { it in 'A'..'Z' || it in 'a'..'z' }
    return if (residue == 0) 0.0 else residue.toDouble() / (residue + latin)
}

private const val NUM = """\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"""

// Units are written attached to the number in Korean (60일, 10퍼센트), which keeps 48 일반 from reading as 48 days.
private val KO_QUANTITY = Regex("""(제\s*)?($NUM)((?:천|백|만|억|조)+)?(\s?원|%|퍼센트|개월|일|월|년|명|인)?""")
private val KO_MAGNITUDE = mapOf('백' to 100L, '천' to 1_000L, '만' to 10_000L, '억' to 100_000_000L, '조' to 1_000_000_000_000L)
private val DATE_BEFORE = Regex("""\d+월\s*$""")
private val MONTH_DAY = Regex("""(1[0-2]|0?[1-9])\.(3[01]|[12][0-9]|0?[1-9])""")

// 제N조·항·호 (and 장·절·관·편·목), the M of 제N조의M, and a bare (N) enumerator (not (3.30일)). 제56기 or 제1차 is not a statute reference.
private val STATUTE_UNIT_AFTER = Regex("""^\s*[조항호장절관편목]""")
private val STATUTE_BRANCH_BEFORE = Regex("""[조항호]의\s*$""")

private fun koUnit(word: String, value: BigDecimal, before: String): MeasureUnit = when (word.trim()) {
    "원" -> MeasureUnit.WON
    "%", "퍼센트" -> MeasureUnit.PERCENT
    "개월" -> MeasureUnit.MONTHS
    "명", "인" -> MeasureUnit.PEOPLE
    // 11월 27일 is a date (value only); 60일 is a duration whose unit matters.
    "일" -> if (DATE_BEFORE.containsMatchIn(before)) MeasureUnit.NONE else MeasureUnit.DAYS
    // 2008년 is a calendar year (English writes the bare number); 3년 is a duration.
    "년" -> if (value.scale() <= 0 && value.toInt() in 1900..2100) MeasureUnit.NONE else MeasureUnit.YEARS
    else -> MeasureUnit.NONE
}

private fun numbers(ko: String): List<SourceEntity> = KO_QUANTITY.findAll(ko).map { m ->
    val (article, digits, magnitude, unit) = m.destructured
    val before = ko.substring(0, m.range.first)
    val after = ko.substring(m.range.last + 1)
    // 제24조 is article 24, not 24 trillion; its 조·항·호 carry no value.
    val multiplier = if (article.isNotEmpty()) 1L else magnitude.fold(1L) { acc, c -> acc * KO_MAGNITUDE.getValue(c) }
    val value = (BigDecimal(digits.replace(",", "")) * BigDecimal(multiplier)).stripTrailingZeros()
    val statute = (article.isNotEmpty() && ('조' in magnitude || STATUTE_UNIT_AFTER.containsMatchIn(after))) ||
        STATUTE_BRANCH_BEFORE.containsMatchIn(before) || (unit.isEmpty() && before.endsWith("(") && after.startsWith(")"))
    val date = MONTH_DAY.matchEntire(digits)?.takeIf { article.isEmpty() && magnitude.isEmpty() && unit == "일" && !before.endsWith(".") }
    when {
        statute -> StatuteRef(m.value.trim(), value)
        date != null -> MonthDay(m.value.trim(), value, date.groupValues[1].toInt(), date.groupValues[2].toInt())
        else -> Quantity(m.value.trim(), value, if (article.isNotEmpty()) MeasureUnit.NONE else koUnit(unit, value, before))
    }
}.distinctBy { when (it) { is Quantity -> it.value to it.unit; is StatuteRef -> it.value to null; else -> it.surface to null } }.toList()

private val KO_LATIN = Regex("""(?<![A-Za-z])[A-Z][A-Z0-9&]+(?![A-Za-z])""")
private val NOT_NAMES = setOf("AM", "PM")

private fun latinNames(ko: String): List<LatinName> =
    KO_LATIN.findAll(ko).map { it.value }.filter { it !in NOT_NAMES }.distinct().map(::LatinName).toList()

// A Korean name ends at a particle or a derived word (법무부령, 금융위원회장), never inside a longer word.
private const val KO_SUFFIX = """(?:령|장관|청장|장)?(?:으로|에서|에게|까지|부터|은|는|이|가|을|를|의|에|와|과|로|도|만)?(?![가-힣])"""

private fun institutions(ko: String): List<Institution> {
    val flat = ko.replace("·", "")
    return INSTITUTIONS.mapNotNull { names ->
        val (korean, english) = names.partition { name -> name.any { it in '가'..'힣' } }
        korean.firstOrNull { Regex("""(?<![가-힣])${Regex.escape(it)}$KO_SUFFIX""").containsMatchIn(flat) }?.let { Institution(it, english) }
    }
}

// N분 전, 삼 분 전, 7일 전까지. In the corpus nearly every one is before a deadline; 2024년 전체 and 24시간 전담 are not.
private val KO_BEFORE = Regex("""(?:\d+|[일이삼사오육칠팔구십]+)\s?(?:분|시간|일|주|개월|년)\s?전(?=$|[\s,.)]|에|까지|부터|입니다|이니|이에|이라|으로|의)""")

// 삼 분 전, 십 분 뒤: the on-device model spells a small number out for speech. Only before a time span, so 이 분 (this person) is no number.
private val KO_SPELLED_SPAN = Regex("""(?<![가-힣])(십[일이]?|[일이삼사오육칠팔구])\s?(?:분|시간)\s?(?=전|후|뒤)""")
private val KO_DIGITS = "일이삼사오육칠팔구".withIndex().associate { (i, c) -> c to i + 1 }

private fun spelledSpans(ko: String): List<Quantity> = KO_SPELLED_SPAN.findAll(ko).map { m ->
    val word = m.groupValues[1]
    val value = if (word.startsWith('십')) 10 + (word.getOrNull(1)?.let(KO_DIGITS::getValue) ?: 0) else KO_DIGITS.getValue(word.single())
    Quantity(m.value.trim(), value.toBigDecimal(), MeasureUnit.NONE)
}.toList()

internal fun sourceEntities(ko: String): List<SourceEntity> =
    numbers(ko) + spelledSpans(ko) + latinNames(ko) + institutions(ko) + listOfNotNull(KO_BEFORE.find(ko)?.let { Before(it.value) })

private val EN_TOKEN = Regex("""$NUM|[A-Za-z]+|%|₩""")
private val EN_MAGNITUDE = mapOf(
    "hundred" to 100L, "thousand" to 1_000L, "k" to 1_000L, "million" to 1_000_000L, "mn" to 1_000_000L, "m" to 1_000_000L,
    "billion" to 1_000_000_000L, "bn" to 1_000_000_000L, "b" to 1_000_000_000L, "trillion" to 1_000_000_000_000L, "tn" to 1_000_000_000_000L,
)
private val EN_WORD_NUMBERS = listOf("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
    .withIndex().associate { (i, w) -> w to (i + 1).toBigDecimal() } + mapOf("once" to BigDecimal.ONE, "twice" to BigDecimal(2))
private val MONTH_NAMES = listOf("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
private val ONE_WORDS = setOf("a", "an", "one", "per", "each")
private val PREFIX_UNITS = setOf("krw", "₩")
private val CONNECTORS = setOf("or", "and", "to")

/** The English line as tokens, with each number's value and the words around it. */
private class EnglishLine(text: String) {
    private val tokens = EN_TOKEN.findAll(text).map { it.value }.toList()
    private val lower = tokens.map { it.lowercase() }

    /** (value, the words that may hold its unit) for every number, numeral word and month name. */
    private val numbers: List<Pair<BigDecimal, Set<String>>> = tokens.indices.mapNotNull { i ->
        val base = tokens[i].takeIf { it.first().isDigit() }?.let { BigDecimal(it.replace(",", "")) }
            ?: EN_WORD_NUMBERS[lower[i]]
            ?: monthNumber(tokens[i])
            ?: return@mapNotNull null
        val magnitude = lower.getOrNull(i + 1)?.let(EN_MAGNITUDE::get)
        val end = if (magnitude != null) i + 1 else i
        (base * BigDecimal(magnitude ?: 1L)).stripTrailingZeros() to (unitWordsAfter(end) + listOfNotNull(lower.getOrNull(i - 1)?.takeIf { it in PREFIX_UNITS }))
    }

    /**
     * Words that may carry the unit of the number ending at [end]: up to three plain words on, read through a shared
     * unit (`60 or 90 days`, `two or more people`). Only KRW and ₩ come before a number, so `90 days, 60 hours` keeps
     * 60 from borrowing days.
     */
    private fun unitWordsAfter(end: Int): Set<String> {
        val words = mutableSetOf<String>()
        var j = end + 1
        var plain = 0
        while (j < lower.size && plain < 3) {
            val word = lower[j++]
            val isNumber = word.first().isDigit() || word in EN_WORD_NUMBERS
            // Read past another number only when it shares the unit (`60 or 90 days`): nothing but a connector in between,
            // so `60 hours, 90 days` and `38.7 points to 29.8%` stop at the second number.
            if (isNumber && (plain > 0 || lower[j - 2] !in CONNECTORS)) break
            if (isNumber || word in CONNECTORS || EN_MAGNITUDE.containsKey(word)) continue
            words += word
            plain++
        }
        return words
    }

    /** A capitalized month name or its 3–4 letter short form (`Nov`, `Sept`) counts as the month's number. */
    private fun monthNumber(token: String): BigDecimal? {
        if (!token.first().isUpperCase()) return null
        val index = MONTH_NAMES.indexOfFirst { val t = token.lowercase(); t == it || (t.length in 3..4 && it.startsWith(t)) }
        return if (index >= 0) (index + 1).toBigDecimal() else null
    }

    private fun hasWord(word: String): Boolean =
        if (word.length <= 3) word in tokens else word.lowercase() in lower

    private fun hasPhrase(phrase: String): Boolean {
        val words = EN_TOKEN.findAll(phrase).map { it.value }.toList()
        return tokens.indices.any { start -> words.indices.all { k -> tokens.getOrNull(start + k)?.let { t -> if (words[k].length <= 3) t == words[k] else t.equals(words[k], ignoreCase = true) } == true } }
    }

    fun has(entity: SourceEntity): Boolean = when (entity) {
        is LatinName -> hasWord(entity.surface)
        is Institution -> entity.english.any(::hasPhrase)
        is Before -> "ago" !in lower
        is StatuteRef -> numbers.any { (value, _) -> value.compareTo(entity.value) == 0 }
        is MonthDay -> numbers.any { (value, _) -> value.compareTo(entity.value) == 0 } ||
            (tokens.any { monthNumber(it)?.toInt() == entity.month } && tokens.any { it.first().isDigit() && BigDecimal(it.replace(",", "")).compareTo(entity.day.toBigDecimal()) == 0 })
        is Quantity -> numbers.any { (value, around) -> value.compareTo(entity.value) == 0 && (entity.unit == MeasureUnit.NONE || around.any { it in entity.unit.words }) } ||
            (entity.value.compareTo(BigDecimal.ONE) == 0 && entity.unit != MeasureUnit.NONE && foldsOne(entity.unit))
    }

    /** 1명당 → per person, 1일 → daily: English drops the 1 into a word. */
    private fun foldsOne(unit: MeasureUnit): Boolean =
        lower.any { it in unit.oneWords } || lower.indices.any { i -> lower[i] in ONE_WORDS && lower.getOrNull(i + 1) in unit.words }
}
