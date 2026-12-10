package com.gemma4.ondevice.ai

private val SENTENCE_END = Regex("""(?<=[.?!])\s+""")
private val CLAUSE_END = Regex("""(?<=,)\s+""")

/**
 * `utterance_chain` (ADR-018): the length rule (ko 70, en 140, ADR-036) holds per utterance, so long text becomes
 * utterances read in a row. Splits at sentence ends, then commas, then spaces, so a number or word is never cut and nothing
 * is dropped.
 */
fun toUtterances(raw: String, locale: AppLocale = AppLocale.KO): List<TtsText> =
    TtsTextSanitizer.clean(raw, locale).split(SENTENCE_END).flatMap { fit(it, locale.utteranceChars) }.filter(String::isNotBlank).map(::TtsText)

private fun fit(text: String, max: Int): List<String> = when {
    text.length <= max -> listOf(text)
    CLAUSE_END.containsMatchIn(text) -> pack(text.split(CLAUSE_END), max).flatMap { fit(it, max) }
    ' ' in text -> pack(text.split(' '), max)
    else -> text.chunked(max)
}

/** Joins neighbouring parts while they fit in one utterance. */
private fun pack(parts: List<String>, max: Int): List<String> = parts.fold(mutableListOf()) { out, part ->
    val last = out.lastOrNull()
    if (last != null && last.length + 1 + part.length <= max) out[out.lastIndex] = "$last $part" else out += part
    out
}
