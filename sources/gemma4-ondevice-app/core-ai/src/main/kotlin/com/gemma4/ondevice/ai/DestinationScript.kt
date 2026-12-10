package com.gemma4.ondevice.ai

/** A related question: [original] goes to `/api/v1/qa` as the gateway checked it; [shown] is what the passenger reads and hears. */
data class SuggestedQuestion(val original: String, val shown: String)

/**
 * A destination briefing in one language: the on-screen [layer2], the question buttons, and the spoken [chain]. The card's
 * body shows [guide], the chain without the questions, because the buttons below it already show them (T-213).
 */
data class DestinationText(val layer2: RefinedTemplate, val questions: List<SuggestedQuestion>, val chain: List<TtsText>, val guide: List<TtsText>, val locale: AppLocale, val calls: List<TranslationCall> = emptyList())

internal fun destinationText(destination: String, layer2: RefinedTemplate, questions: List<SuggestedQuestion>, locale: AppLocale, category: String?): DestinationText {
    fun utterances(asked: List<String>) = destinationUtterances(destination, layer2.answerSummary, asked, locale, category)
    return DestinationText(layer2, questions, chain = utterances(questions.map { it.shown }), guide = utterances(emptyList()), locale = locale)
}

/**
 * `destination_briefing` (ADR-018) as a chain of utterances: where the car is heading, the central LLM's destination
 * context with any promise sentence dropped, then the related questions to pick from.
 *
 * [category] is the index label when the gateway matched by category (v2.4.1): its context is what to know at that
 * kind of place, so a framing line comes first and the context does not sound like a fact about the destination.
 */
fun destinationUtterances(destination: String, context: String, questions: List<String>, locale: AppLocale = AppLocale.KO, category: String? = null): List<TtsText> {
    val en = locale == AppLocale.EN
    val heading = if (en) "You are heading to $destination." else "현재 $destination${toParticle(destination)} 가고 있습니다."
    val spokenContext = withoutPromiseSentences(context)
    val framing = if (category == null || spokenContext.isEmpty()) emptyList() else listOf(if (en) "Here is general information for this type of place." else "${category}에서 알아 둘 내용입니다.")
    val ask = if (questions.isEmpty()) emptyList() else listOf(if (en) "Would you like to know about these?" else "혹시 이런 정보가 궁금하신가요?")
    val numbered = questions.mapIndexed { i, q -> if (en) "Number ${i + 1}, $q" else "${i + 1}번, $q" }
    return (listOf(heading) + framing + spokenContext + ask + numbered).flatMap { toUtterances(it, locale) }
}

/** 로 after a vowel or ㄹ, 으로 after any other final consonant; non-Korean endings take 로. */
private fun toParticle(name: String): String {
    val last = name.trim().lastOrNull() ?: return "로"
    if (last !in '가'..'힣') return "로"
    val finalConsonant = (last - '가') % 28
    return if (finalConsonant == 0 || finalConsonant == 8) "로" else "으로"
}

/** Space after punctuation or a sentence-final ending; a connective like 모셔다 is not an end. */
private val SENTENCE_END = Regex("""(?<=[.?!]|니다|어요|아요|에요|예요|게요|죠)\s+""")

/** An action verb followed by a first-person promise ending: 안내하겠습니다, 알려 드릴게요, 모셔다 드릴게요. */
private val PROMISE = Regex("""(안내|모시|모셔|예약|연결|알려|찾아|바꿔|변경|호출)(해|다)?\s*(하겠|드리|드릴|할게|할께|합니다|해요)""")

/** Any verb: 드리겠·드릴·드려요 offer the listener a service, and an ㄹ-final syllable before 게요 is the speaker's own pledge (T-191). */
private val PLEDGE = Regex("드리겠|드릴|드려요|[" + ('가'..'힣').filter { (it - '가') % 28 == 8 }.joinToString("") + "][게께]요")

/** Drops sentences promising what the app cannot do: it does not guide, book or call (T-070). */
internal fun withoutPromiseSentences(text: String): String =
    SENTENCE_END.split(text).filterNot { PROMISE.containsMatchIn(it) || PLEDGE.containsMatchIn(it) }.joinToString(" ").trim()
