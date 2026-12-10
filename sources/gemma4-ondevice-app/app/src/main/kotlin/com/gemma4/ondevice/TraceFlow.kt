package com.gemma4.ondevice

import com.gemma4.ondevice.ai.AppLocale
import com.gemma4.ondevice.telemetry.Attr
import com.gemma4.ondevice.telemetry.PayloadKey
import com.gemma4.ondevice.telemetry.Span
import com.gemma4.ondevice.telemetry.SpanContext
import com.gemma4.ondevice.telemetry.SpanStatus
import com.gemma4.ondevice.telemetry.TraceStage
import kotlinx.serialization.json.JsonPrimitive
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.cancellation.CancellationException

/** What a stage reports: allowlisted [attributes], a dev-only [payload] and how it ended. */
internal data class StageFacts(
    val attributes: Map<Attr, JsonPrimitive> = emptyMap(),
    val payload: Map<PayloadKey, String> = emptyMap(),
    val status: SpanStatus = SpanStatus.COMPLETED,
)

/**
 * Runs [call] as the stage span at [context], minted first so [call] can pass its headers on and the gateway parents
 * under it. Once those headers may have gone out the span is sent whatever happens: failed when [call] throws, skipped
 * when a newer request cancels it, or the gateway's spans under it would have no parent.
 */
internal suspend fun <T> tracedStage(
    stage: TraceStage, context: SpanContext, clock: () -> Long, send: (Span) -> Unit,
    call: suspend (SpanContext) -> T, facts: (result: T, elapsedMs: Long) -> StageFacts,
): T {
    val started = clock()
    fun sendAs(status: SpanStatus) = send(Span(context, stage, started, clock(), status = status))
    val result = try {
        call(context)
    } catch (e: CancellationException) {
        sendAs(SpanStatus.SKIPPED)
        throw e
    } catch (e: Exception) {
        sendAs(SpanStatus.FAILED)
        throw e
    }
    val ended = clock()
    val f = facts(result, ended - started)
    send(Span(context, stage, started, ended, f.attributes, f.payload, f.status))
    return result
}

/**
 * One trace; its stages are children of [root], and the root TRIGGER span goes out once, at delivery or as skipped.
 */
internal class TraceFlow(val root: SpanContext, private val destination: String, private val clock: () -> Long, private val send: (Span) -> Unit) {
    val startedAt = clock()
    private val finished = AtomicBoolean(false)

    /** A new child context, e.g. the tag a TTS chain carries until the player reports its end. */
    fun tag(): SpanContext = root.child()

    /** Runs [call] as a stage span under this flow's root; see [tracedStage]. */
    suspend fun <T> stage(stage: TraceStage, context: SpanContext = tag(), call: suspend (SpanContext) -> T, facts: (result: T, elapsedMs: Long) -> StageFacts = { _, _ -> StageFacts() }): T =
        tracedStage(stage, context, clock, send, call, facts)

    /** A stage whose time was measured elsewhere (a translation pass, a pipeline that ran several stages in one call). */
    fun emit(stage: TraceStage, context: SpanContext = tag(), startMs: Long = clock(), endMs: Long = startMs, facts: StageFacts) {
        send(Span(context, stage, startMs, endMs, facts.attributes, facts.payload, facts.status))
    }

    /** Sends the root span. Only the first call counts, so a delivery and the cleanup of a cancelled flow cannot both send it. */
    fun finish(attributes: Map<Attr, JsonPrimitive>, status: SpanStatus = SpanStatus.COMPLETED) {
        if (finished.compareAndSet(false, true)) send(Span(root, TraceStage.TRIGGER, startedAt, clock(), attributes, status = status))
    }

    /** The flow delivered [kind] (null: nothing to show, e.g. no evidence) to a [profile] and spoke it in [voice]. */
    fun delivered(kind: MonitorLog.Output?, profile: AppLocale, voice: AppLocale?) =
        finish(TraceFacts.trigger(kind, profile, voice, destination, TraceFacts.timeLocal(startedAt)))

    /** The flow ended with no delivery: cancelled by a newer request, or nothing came of it. */
    fun skipped(profile: AppLocale) =
        finish(TraceFacts.trigger(null, profile, null, destination, TraceFacts.timeLocal(startedAt)), SpanStatus.SKIPPED)
}
