package com.gemma4.ondevice.ai

/**
 * Makes Layer 1 text speakable within one utterance (ko 70, en 140 chars) without changing any number: thousands separators and decimals
 * stay, `3~5` becomes a spoken range, `5%` a spoken percent, clock colons stay, and any other symbol between
 * digits becomes a space so `2024-03-31` never turns into `20240331`.
 */
object TtsTextSanitizer {
    private val tableBar = Regex("""\|""")
    private val range = Regex("""(\d)\s*~\s*(?=\d)""")
    private val percent = Regex("""(\d)\s*%""")
    private val symbolBetweenDigits = Regex("""(\d)[^\p{IsHangul}A-Za-z0-9\s.,?!:]+(?=\d)""")
    private val nonClockColon = Regex("""(?<!\d):|:(?!\d)""")
    private val disallowed = Regex("""[^\p{IsHangul}A-Za-z0-9\s.,?!:]""")
    private val whitespace = Regex("""\s+""")

    fun sanitize(raw: String, locale: AppLocale = AppLocale.KO): TtsText = TtsText(fitToLimit(clean(raw, locale), locale.utteranceChars))

    /** The speakable text before the length cut; [toUtterances] splits it instead of cutting. */
    internal fun clean(raw: String, locale: AppLocale): String {
        val en = locale == AppLocale.EN
        return raw
            .replace(tableBar, " ")
            .replace(range) { it.groupValues[1] + if (en) " to " else "에서 " }
            .replace(percent) { it.groupValues[1] + if (en) " percent" else "퍼센트" }
            .replace(symbolBetweenDigits, "$1 ")
            .replace(nonClockColon, "")
            .replace(disallowed, "")
            .replace(whitespace, " ")
            .trim()
    }

    /** Cuts at the last space before the limit so a number or word is never spoken half; text with no space keeps the hard cut. */
    private fun fitToLimit(text: String, max: Int): String {
        if (text.length <= max) return text
        val cut = text.take(max)
        val lastSpace = cut.lastIndexOf(' ')
        return (if (lastSpace > 0 && !text[max].isWhitespace()) cut.take(lastSpace) else cut).trimEnd()
    }
}
