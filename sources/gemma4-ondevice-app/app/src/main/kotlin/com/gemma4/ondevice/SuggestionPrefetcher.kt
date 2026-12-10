package com.gemma4.ondevice

import com.gemma4.ondevice.ai.DestinationMatch
import com.gemma4.ondevice.ai.MatchOrigin
import com.gemma4.ondevice.ai.MatchRule
import com.gemma4.ondevice.ai.QaRequest
import com.gemma4.ondevice.rag.PlaceMatch
import com.gemma4.ondevice.rag.QaOutcome
import com.gemma4.ondevice.telemetry.SpanContext
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

/**
 * Fetches the answers to a destination briefing's related questions ahead of time, one at a time, because the dev
 * central LLM host answers serially (T-058). A passenger's own question comes first: [cancel] yields the host to it.
 */
class SuggestionPrefetcher(scope: CoroutineScope, private val ask: suspend (String) -> QaOutcome) {
    private val _answers = MutableStateFlow<Map<String, QaOutcome>>(emptyMap())
    val answers: StateFlow<Map<String, QaOutcome>> = _answers.asStateFlow()
    private val pending = LatestRequest(scope)

    /** Replaces any earlier questions and their answers. */
    fun start(questions: List<String>) {
        _answers.value = emptyMap()
        pending.launch { questions.forEach { q -> keep(q, ask(q)) } }
    }

    fun cancel() = pending.cancel()

    /**
     * A picked related question: a kept answer opens without asking again, so going back to the destination card and
     * picking it twice costs nothing; otherwise prefetching yields the serial host and the answer is asked and kept.
     */
    suspend fun answer(question: String): QaOutcome = _answers.value[question] ?: run { cancel(); ask(question).also { keep(question, it) } }

    /** A local fallback is not an answer to keep: the next pick asks the central server again. */
    private fun keep(question: String, answer: QaOutcome) {
        if (answer !is QaOutcome.LocalFallback) _answers.update { it + (question to answer) }
    }
}

/**
 * Where a destination card's related questions were checked: the on-device [place] picks `poi_category` and
 * `domain_tag`, and the gateway's [match] goes back as the prefetch sent it, so `/api/v1/qa` searches the same scope
 * by the same criterion (contract v2.4.0, H-T076). A passenger's own question only borrows its match ([inTrip]). [root] is the
 * destination briefing's trace root: the prefetch calls for its related questions are its children (T-157).
 */
data class SuggestionScope(val place: PlaceMatch, val match: DestinationMatch, private val destinationWords: List<String>, val root: SpanContext) {
    fun request(question: String) = QaRequest(question, place.poiCategory, place.domainTag, match = match, matchOrigin = MatchOrigin.SUGGESTION)

    /** ADR-045 ⑥: a category answer is about that kind of place, so its lines naming the destination are not shown. */
    val namedWords: List<String> get() = if (match.rule == MatchRule.CATEGORY) destinationWords else emptyList()
}

/**
 * A passenger's own question in this trip goes with the trip's match as `match_origin: direct` (contract v2.7.0, T-213).
 * The gateway applies the scope only when the question names or points at the match, so the app does not judge the words
 * a second time. The names to check the answer for go with it: a category match must never leave without them (ADR-045 ⑥).
 * No scope (a new trip clears it) leaves the request as it was.
 */
internal fun QaRequest.inTrip(scope: SuggestionScope?): Pair<QaRequest, List<String>> =
    if (scope == null) this to emptyList() else copy(match = scope.match, matchOrigin = MatchOrigin.DIRECT) to scope.namedWords
