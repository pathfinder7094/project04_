package com.gemma4.ondevice

import com.gemma4.ondevice.ai.AppLocale
import com.gemma4.ondevice.telemetry.SpanContext
import com.gemma4.ondevice.telemetry.SpanId
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Bottom voice bar: reads a chain of utterances; stop keeps the place, play resumes there, replay starts over.
 * It lives in the Application with the TTS engine, so opening, swiping or closing the evidence modal never touches it.
 */
class UtterancePlayer(
    private val engine: Engine,
    private val clock: () -> Long = System::currentTimeMillis,
    private val onEvent: (Event) -> Unit = {},
) {
    /**
     * T-151 MON-014: how a chain left the bar, or what became of a held automatic briefing. The monitor log prints counts
     * and codes only; the [utterances] and [tag] (T-157) are for the trace span, which keeps the text to a dev payload.
     */
    sealed interface Event

    /** [read] of [total] utterances were played to the end when the chain ended by [cause]; it played from [startedAtMs] to [endedAtMs]. */
    data class ChainEnd(
        val cause: Cause, val read: Int, val total: Int,
        val tag: SpanContext?, val startedAtMs: Long, val endedAtMs: Long, val utterances: List<String>, val locale: AppLocale,
    ) : Event

    /** A briefing [startWhenFree] held back while another chain was read; [tag] and [utterances] are that briefing's own. */
    data class Held(val outcome: HeldOutcome, val tag: SpanContext?, val utterances: List<String>) : Event

    enum class Cause { COMPLETED, STOPPED, REPLACED, RESTARTED }

    /** RESUMED and SKIPPED are for a chain an arrival countdown cut (ADR-065 supplement 1): read on from the cut sentence, or not. */
    enum class HeldOutcome { PLAYED, REPLACED, DROPPED, RESUMED, SKIPPED }

    /** Who put the chain in the bar (ADR-065 and its supplement 1): the passenger's chains play at once, automatic ones wait, a countdown cuts an automatic one. */
    private enum class Kind { PASSENGER, AUTOMATIC, COUNTDOWN }

    interface Engine {
        /** Speaks [text] after whatever is queued, or instead of it when [flush]. Returns false when nothing will play. */
        fun speak(text: String, locale: AppLocale, flush: Boolean, id: String): Boolean
        fun stop()
    }

    data class State(val utterances: List<String> = emptyList(), val locale: AppLocale = AppLocale.KO, val next: Int = 0, val speaking: Boolean = false)

    private val _state = MutableStateFlow(State())
    val state: StateFlow<State> = _state.asStateFlow()

    /** Each chain or restart gets a new generation, so a late callback from an earlier one is ignored. */
    private var generation = 0

    /** [resumed]: the rest of a chain a countdown cut, starting with [resumeLead]. */
    private class Waiting(val utterances: List<String>, val locale: AppLocale, val tag: SpanContext?, val kind: Kind, val resumed: Boolean = false)

    /** An automatic briefing held back until the chain being read ends, or the rest of a chain a countdown cut. */
    private var waiting: Waiting? = null

    /** The trace tag of the chain in the bar, when it last began to play, who put it there and whether it is a resumed one. */
    private var chainTag: SpanContext? = null
    private var playingSince = 0L
    private var chainKind = Kind.PASSENGER
    private var chainResumed = false

    /** Countdown thresholds (minutes) handed to the bar since they were last armed (T-152 0-b). */
    private val countdowns = mutableSetOf<Int>()

    /** Puts [utterances] in the bar without speaking, stopping whatever was playing. */
    @Synchronized
    fun load(utterances: List<String>, locale: AppLocale) = place(utterances, locale, null)

    private fun place(utterances: List<String>, locale: AppLocale, tag: SpanContext?, kind: Kind = Kind.PASSENGER, resumed: Boolean = false) {
        if (_state.value.speaking) engine.stop()
        cut(Cause.REPLACED)
        generation++
        chainTag = tag
        chainKind = kind
        chainResumed = resumed
        _state.value = State(utterances, locale)
    }

    /** The passenger's chain. [tag] ties the chain's TTS span to the briefing that made it; null leaves it out of the trace. */
    @Synchronized
    fun start(utterances: List<String>, locale: AppLocale, tag: SpanContext? = null): Boolean = begin(Waiting(utterances, locale, tag, Kind.PASSENGER))

    private fun begin(chain: Waiting): Boolean {
        place(chain.utterances, chain.locale, chain.tag, chain.kind, chain.resumed)
        return playFrom(0)
    }

    /**
     * An automatic briefing (arrival countdown, destination) never cuts the chain being read (T-112): it plays when that
     * chain ends, and a newer one replaces it. Anything the passenger does with the bar drops it.
     */
    @Synchronized
    fun startWhenFree(utterances: List<String>, locale: AppLocale, tag: SpanContext? = null): Boolean = whenFree(Waiting(utterances, locale, tag, Kind.AUTOMATIC))

    private fun whenFree(chain: Waiting): Boolean {
        if (!_state.value.speaking) return begin(chain)
        waiting?.let { onEvent(Held(if (it.resumed) HeldOutcome.SKIPPED else HeldOutcome.REPLACED, it.tag, it.utterances)) }
        waiting = chain
        return true
    }

    /**
     * An arrival countdown has to be heard on time (ADR-065 supplement 1): it cuts an automatic chain at once, and the
     * rest of that chain, from the sentence it cut, waits behind it after [resumeLead]. It still waits for a chain the
     * passenger started. Once a nearer countdown was handed over (T-152 0-b) a farther one is dropped, so the one that
     * stays does not depend on which generation finished first; that returns false.
     */
    @Synchronized
    fun startCountdown(minutes: Int, utterances: List<String>, locale: AppLocale, tag: SpanContext? = null): Boolean {
        val countdown = Waiting(utterances, locale, tag, Kind.COUNTDOWN)
        if (countdowns.any { it < minutes }) {
            onEvent(Held(HeldOutcome.DROPPED, tag, utterances))
            return false
        }
        countdowns += minutes
        val s = _state.value
        if (!s.speaking || chainKind == Kind.PASSENGER) return whenFree(countdown)
        val resume = if (chainKind == Kind.AUTOMATIC) {
            // The cut sentence is read again from its start; a resumed chain keeps its single lead line.
            val rest = s.utterances.drop(maxOf(s.next, if (chainResumed) 1 else 0))
            Waiting(listOf(resumeLead(s.locale)) + rest, s.locale, chainTag?.copy(span = SpanId.mint()), Kind.AUTOMATIC, resumed = true)
        } else null
        val kept = waiting ?: resume
        if (resume != null && kept !== resume) onEvent(Held(HeldOutcome.SKIPPED, resume.tag, resume.utterances))
        waiting = null
        begin(countdown)
        waiting = kept
        return true
    }

    /** Countdowns at or below [atOrBelow] minutes may speak again: a new drive, or a dev jump that re-armed them. */
    @Synchronized
    fun rearmCountdowns(atOrBelow: Int) {
        countdowns.removeAll { it <= atOrBelow }
    }

    /** The drive arrived or ended: the rest of a cut chain is not read any more. */
    @Synchronized
    fun skipResume() {
        waiting?.takeIf { it.resumed }?.let {
            onEvent(Held(HeldOutcome.SKIPPED, it.tag, it.utterances))
            waiting = null
        }
    }

    /** Resumes at the first unread utterance, or starts over when the chain was read to the end. Either way the chain is now the passenger's. */
    @Synchronized
    fun play(): Boolean {
        chainKind = Kind.PASSENGER
        return _state.value.let { playFrom(if (it.next >= it.utterances.size) 0 else it.next) }
    }

    @Synchronized
    fun replay(): Boolean {
        chainKind = Kind.PASSENGER
        return playFrom(0)
    }

    @Synchronized
    fun stop() {
        engine.stop()
        cut(Cause.STOPPED)
        generation++
        _state.value = _state.value.copy(speaking = false)
    }

    /** Engine callback: utterance [id] finished playing. */
    @Synchronized
    fun onDone(id: String) {
        val (gen, index) = id.split('-').mapNotNull(String::toIntOrNull).takeIf { it.size == 2 } ?: return
        if (gen != generation) return
        val next = index + 1
        _state.value = _state.value.copy(next = next, speaking = next < _state.value.utterances.size)
        if (_state.value.speaking) return
        chainEnd(Cause.COMPLETED, next)
        waiting?.let {
            waiting = null
            onEvent(Held(if (it.resumed) HeldOutcome.RESUMED else HeldOutcome.PLAYED, it.tag, it.utterances))
            begin(it)
        }
    }

    /** Ends the chain being read by [cause], and drops a held briefing with it. */
    private fun cut(cause: Cause) {
        waiting?.let { onEvent(Held(if (it.resumed) HeldOutcome.SKIPPED else HeldOutcome.DROPPED, it.tag, it.utterances)) }
        waiting = null
        _state.value.let { if (it.speaking) chainEnd(cause, it.next) }
    }

    private fun chainEnd(cause: Cause, read: Int) {
        val chain = _state.value.utterances
        onEvent(ChainEnd(cause, read, chain.size, chainTag, playingSince, clock(), chain, _state.value.locale))
        // A resumed or replayed chain ends again: its next span is a sibling, not a second span with this id.
        chainTag = chainTag?.copy(span = SpanId.mint())
    }

    private fun playFrom(from: Int): Boolean {
        val s = _state.value
        if (s.speaking) chainEnd(Cause.RESTARTED, s.next)
        playingSince = clock()
        generation++
        val ok = s.utterances.isNotEmpty() && (from until s.utterances.size).all { i -> engine.speak(s.utterances[i], s.locale, flush = i == from, id = "$generation-$i") }
        _state.value = s.copy(next = from, speaking = ok)
        return ok
    }

    companion object {
        /** Read before the rest of a chain a countdown cut (ADR-065 supplement 1), in that chain's language. */
        fun resumeLead(locale: AppLocale) = when (locale) {
            AppLocale.KO -> "중간에 끊겼던 안내를 이어서 알려 드리겠습니다"
            AppLocale.EN -> "Now continuing the guidance that was cut off"
        }
    }
}
