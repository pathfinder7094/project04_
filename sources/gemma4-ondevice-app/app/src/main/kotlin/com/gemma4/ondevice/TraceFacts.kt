package com.gemma4.ondevice

import com.gemma4.ondevice.ai.AppLocale
import com.gemma4.ondevice.ai.Briefing
import com.gemma4.ondevice.ai.BriefingSource
import com.gemma4.ondevice.ai.PiiKind
import com.gemma4.ondevice.ai.PromptBuilder
import com.gemma4.ondevice.ai.RefinedTemplate
import com.gemma4.ondevice.ai.Rewrite
import com.gemma4.ondevice.ai.RewriteIntent
import com.gemma4.ondevice.ai.RuleQueryRewriter
import com.gemma4.ondevice.ai.TranslationCall
import com.gemma4.ondevice.rag.PrefetchResult
import com.gemma4.ondevice.rag.QaOutcome
import com.gemma4.ondevice.telemetry.Attr
import com.gemma4.ondevice.telemetry.PayloadKey
import com.gemma4.ondevice.telemetry.Span
import com.gemma4.ondevice.telemetry.SpanStatus
import com.gemma4.ondevice.telemetry.TraceStage
import com.gemma4.ondevice.telemetry.attrs
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonPrimitive
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter

/**
 * T-157: what each stage puts in its span, as plain functions; attributes are codes and counts, text goes to the dev-only payload.
 */
internal object TraceFacts {
    private val json = Json { encodeDefaults = true }
    private val localTime = DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ss")

    fun timeLocal(epochMs: Long): String = localTime.format(Instant.ofEpochMilli(epochMs).atZone(ZoneId.systemDefault()))

    fun queryRewrite(utterance: String, rewrite: Rewrite): StageFacts {
        val removed = PiiKind.entries.map { kind -> kind.attr to rewrite.piiRemoved[kind] }.toTypedArray()
        return StageFacts(
            attrs(
                Attr.CHARS_INPUT to utterance.trim().length,
                Attr.CHARS_OUTPUT to rewrite.request.query.length,
                Attr.REWRITE_APPLIED to (rewrite.translated || rewrite.intent == RewriteIntent.FOLLOW_UP),
                Attr.REWRITE_INTENT to rewrite.intent.code,
                *removed,
            ),
            mapOf(PayloadKey.INPUT to RuleQueryRewriter.scrubPii(utterance), PayloadKey.OUTPUT to rewrite.request.query, PayloadKey.INTENT to rewrite.intent.code),
        )
    }

    private val PiiKind.attr: Attr
        get() = when (this) {
            PiiKind.EMAIL -> Attr.PII_REMOVED_EMAIL
            PiiKind.PHONE -> Attr.PII_REMOVED_PHONE
            PiiKind.RRN -> Attr.PII_REMOVED_RRN
            PiiKind.ACCOUNT -> Attr.PII_REMOVED_ACCOUNT
            PiiKind.DIGITS -> Attr.PII_REMOVED_DIGITS
        }

    fun centralQa(outcome: QaOutcome, latencyMs: Long): StageFacts = when (outcome) {
        is QaOutcome.Central -> StageFacts(
            attrs(Attr.ENGINE to "central:${outcome.modelVersion}", Attr.LATENCY_MS to latencyMs),
            mapOf(PayloadKey.REFINED_TEMPLATE to json.encodeToString(RefinedTemplate.serializer(), outcome.template)),
        )
        is QaOutcome.NoEvidence -> StageFacts(attrs(Attr.ENGINE to "central", Attr.LATENCY_MS to latencyMs))
        is QaOutcome.LocalFallback -> StageFacts(attrs(Attr.ENGINE to "central", Attr.LATENCY_MS to latencyMs), status = SpanStatus.FAILED)
    }

    /** An offline top-50 answer stood in for the central one. */
    fun offlineAnswer() = StageFacts(attrs(Attr.CACHE_HIT to true, Attr.ENGINE to "offline_top50"))

    fun prefetch(result: PrefetchResult, latencyMs: Long, destinationContext: String?) = StageFacts(
        attrs(Attr.LATENCY_MS to latencyMs),
        if (destinationContext == null) emptyMap() else mapOf(PayloadKey.DESTINATION_CONTEXT to destinationContext),
        if (result is PrefetchResult.Unavailable) SpanStatus.FAILED else SpanStatus.COMPLETED,
    )

    fun dedup(suppressed: Boolean) = StageFacts(status = if (suppressed) SpanStatus.SKIPPED else SpanStatus.COMPLETED)

    fun cacheLookup(hit: Boolean) = StageFacts(attrs(Attr.CACHE_HIT to hit))

    /** [maskedPrompt] is the prompt with the profile label hidden; a briefing no model wrote has none. Tokens are left out when the engine gave none. */
    fun inference(briefing: Briefing, latencyMs: Long, maskedPrompt: String?): StageFacts {
        val model = briefing.source == BriefingSource.ON_DEVICE_LLM
        return StageFacts(
            attrs(
                Attr.ENGINE to briefing.engineId,
                Attr.LATENCY_MS to latencyMs,
                Attr.TOKENS_INPUT to briefing.usage?.input,
                Attr.TOKENS_OUTPUT to briefing.usage?.output,
                Attr.CHARS_OUTPUT to briefing.text.value.length,
                Attr.PROMPT_TEMPLATE to PromptBuilder.TEMPLATE_NAME.takeIf { model },
                Attr.PROMPT_VERSION to PromptBuilder.TEMPLATE_VERSION.takeIf { model },
                Attr.PROMPT_HASH to PromptBuilder.TEMPLATE_HASH.takeIf { model },
            ),
            buildMap {
                if (model && maskedPrompt != null) put(PayloadKey.PROMPT, maskedPrompt)
                put(PayloadKey.OUTPUT, briefing.text.value)
            },
        )
    }

    fun sanitize(text: String, locale: AppLocale) =
        StageFacts(attrs(Attr.CHARS_OUTPUT to text.length, Attr.UTTERANCE_WITHIN_LIMIT to withinLimit(listOf(text), locale)))

    fun translation(call: TranslationCall) = StageFacts(
        attrs(
            Attr.TRANSLATION_LAYER to call.layer.name.lowercase(),
            Attr.TRANSLATION_LINES to call.lines.size,
            Attr.TRANSLATION_REFUSED_LINES to call.lines.count { it.isNotEmpty() },
            Attr.TRANSLATION_GATE_REASONS to MonitorLog.reasons(call),
            Attr.LATENCY_MS to call.latencyMs,
        ),
        mapOf(PayloadKey.INPUT to call.source.joinToString("\n"), PayloadKey.OUTPUT to call.output.joinToString("\n") { it.orEmpty() }),
    )

    /** [path] is the gateway's TMAP route (null: none came back); its last point is the destination's coordinate. */
    fun route(start: String, destination: String, timeLocal: String, path: List<GeoPoint>?) = StageFacts(
        attrs(
            Attr.LOCATION_START to start, Attr.LOCATION_DESTINATION to destination, Attr.TIME_LOCAL to timeLocal,
            Attr.LOCATION_LAT to path?.lastOrNull()?.lat, Attr.LOCATION_LON to path?.lastOrNull()?.lng,
        ),
        status = if (path != null) SpanStatus.COMPLETED else SpanStatus.FAILED,
    )

    // shortcut: the root carries no car position, the car exists only as a canvas length along the projected polyline; the route span holds the destination coordinate.
    /** The root span of a flow; [kind] is null when nothing was delivered and [voice] is the language it was spoken in. */
    fun trigger(kind: MonitorLog.Output?, profile: AppLocale, voice: AppLocale?, destination: String, timeLocal: String): Map<Attr, JsonPrimitive> = attrs(
        Attr.OUTPUT_KIND to kind?.name?.lowercase(),
        Attr.TRANSLATION_FALLBACK_KO to (profile == AppLocale.EN && voice == AppLocale.KO).takeIf { kind != null },
        Attr.LOCATION_DESTINATION to destination,
        Attr.TIME_LOCAL to timeLocal,
    )

    /** Each utterance within its language's size: 70 Korean or 140 English characters (ADR-036). */
    fun withinLimit(utterances: List<String>, locale: AppLocale) = utterances.all { it.length <= locale.utteranceChars }

    /** The TTS span of a chain that ended, or of a held briefing that never played; null for an untagged one or one that played or resumed. */
    fun voiceSpan(event: UtterancePlayer.Event, clock: () -> Long): Span? = when (event) {
        is UtterancePlayer.ChainEnd -> event.tag?.let {
            Span(
                it, TraceStage.TTS, event.startedAtMs, event.endedAtMs,
                attrs(
                    Attr.TTS_UTTERANCES to event.total,
                    Attr.TTS_READ to event.read,
                    Attr.TTS_PLAY_MS to event.endedAtMs - event.startedAtMs,
                    Attr.TTS_END to event.cause.name.lowercase(),
                    Attr.UTTERANCE_WITHIN_LIMIT to withinLimit(event.utterances, event.locale),
                ),
                mapOf(PayloadKey.UTTERANCES to event.utterances.joinToString("\n")),
            )
        }
        // A played or resumed chain sends its own span when it ends.
        is UtterancePlayer.Held -> event.tag?.takeIf { event.outcome !in setOf(UtterancePlayer.HeldOutcome.PLAYED, UtterancePlayer.HeldOutcome.RESUMED) }?.let {
            val now = clock()
            Span(
                it, TraceStage.TTS, now, now,
                attrs(Attr.TTS_HELD to event.outcome.name.lowercase(), Attr.TTS_READ to 0),
                mapOf(PayloadKey.UTTERANCES to event.utterances.joinToString("\n")),
                SpanStatus.SKIPPED,
            )
        }
    }
}
