package com.gemma4.ondevice.telemetry

import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.coroutines.withTimeoutOrNull

/** The processing stages of one trace. The first seven keep their order: `stage_index` is `ordinal + 1`. */
enum class TraceStage {
    TRIGGER,
    RAG_PREFETCH,
    DEDUP_CHECK,
    CACHE_LOOKUP,
    INFERENCE,
    SANITIZE,
    TTS,
    ROUTE,
    QUERY_REWRITE,
    CENTRAL_QA,
    TRANSLATION;

    val spanName: String get() = "app.${name.lowercase()}"
}

/**
 * The only span attribute keys the app can build (contract v2.5.0). [locationTime] values get the `location_time` mark
 * so a viewer can hide them; every other value is a code, a count or a flag, never text from a person.
 */
enum class Attr(val key: String, val locationTime: Boolean = false) {
    ENGINE("engine"),
    LATENCY_MS("latency_ms"),
    TOKENS_INPUT("tokens.input"),
    TOKENS_OUTPUT("tokens.output"),
    CHARS_INPUT("chars.input"),
    CHARS_OUTPUT("chars.output"),
    REWRITE_APPLIED("rewrite.applied"),
    REWRITE_INTENT("rewrite.intent"),
    PII_REMOVED_EMAIL("pii.removed.email"),
    PII_REMOVED_PHONE("pii.removed.phone"),
    PII_REMOVED_RRN("pii.removed.rrn"),
    PII_REMOVED_ACCOUNT("pii.removed.account"),
    PII_REMOVED_DIGITS("pii.removed.digits"),
    UTTERANCE_WITHIN_LIMIT("utterance.within_limit"),
    CACHE_HIT("cache.hit"),
    PROMPT_TEMPLATE("prompt.template"),
    PROMPT_VERSION("prompt.version"),
    PROMPT_HASH("prompt.hash"),
    TRANSLATION_LAYER("translation.layer"),
    TRANSLATION_LINES("translation.lines"),
    TRANSLATION_REFUSED_LINES("translation.refused_lines"),
    TRANSLATION_GATE_REASONS("translation.gate_reasons"),
    OUTPUT_KIND("output.kind"),
    TRANSLATION_FALLBACK_KO("translation.fallback_ko"),
    TTS_UTTERANCES("tts.utterances"),
    TTS_READ("tts.read"),
    TTS_PLAY_MS("tts.play_ms"),
    TTS_END("tts.end"),
    TTS_HELD("tts.held"),
    SESSION_ID("session.id"),
    DEVICE_OS_VERSION("device.os_version"),
    DEVICE_MODEL("device.model"),
    LOCATION_START("location.start", locationTime = true),
    LOCATION_DESTINATION("location.destination", locationTime = true),
    LOCATION_LAT("location.lat", locationTime = true),
    LOCATION_LON("location.lon", locationTime = true),
    TIME_LOCAL("time.local", locationTime = true),
}

/** The only payload keys a devEmulator build sends, each value scrubbed first. */
enum class PayloadKey(val key: String) {
    INPUT("input"),
    OUTPUT("output"),
    INTENT("intent"),
    REFINED_TEMPLATE("refined_template"),
    PROMPT("prompt"),
    UTTERANCES("utterances"),
    DESTINATION_CONTEXT("destination_context"),
}

/** Matches the contract `status` enum. */
enum class SpanStatus { COMPLETED, FAILED, SKIPPED }

/** One processing stage of a trace: where it sits, when it ran, and its allowlisted [attributes]. */
data class Span(
    val context: SpanContext,
    val stage: TraceStage,
    val startMs: Long,
    val endMs: Long,
    val attributes: Map<Attr, JsonPrimitive> = emptyMap(),
    val payload: Map<PayloadKey, String> = emptyMap(),
    val status: SpanStatus = SpanStatus.COMPLETED,
)

/** Attribute map from pairs: String, Number and Boolean values only; a null value is left out. */
fun attrs(vararg pairs: Pair<Attr, Any?>): Map<Attr, JsonPrimitive> = buildMap {
    for ((attr, value) in pairs) {
        put(attr, when (value) {
            null -> continue
            is String -> JsonPrimitive(value)
            is Number -> JsonPrimitive(value)
            is Boolean -> JsonPrimitive(value)
            else -> throw IllegalArgumentException("attribute ${attr.key} takes a string, number or boolean, not ${value::class.simpleName}")
        })
    }
}

/** Wire body of `POST /api/v1/trace-event`: the legacy fields plus the v2.5.0 span fields. */
@Serializable
data class TraceEvent(
    @SerialName("trace_id") val traceId: String,
    @SerialName("session_id") val sessionId: String,
    @SerialName("event_type") val eventType: String,
    val stage: String,
    val status: String = "COMPLETED",
    val source: String = "LOCAL",
    @SerialName("duration_ms") val durationMs: Long,
    val metadata: Map<String, JsonPrimitive>,
    @SerialName("span_id") val spanId: String,
    @SerialName("parent_span_id") val parentSpanId: String? = null,
    val name: String,
    @SerialName("start_ms") val startMs: Long,
    @SerialName("end_ms") val endMs: Long,
    val attributes: Map<String, JsonPrimitive>,
    val sensitivity: Map<String, String> = emptyMap(),
    val payload: Map<String, String>? = null,
)

object CredentialRedactor {
    const val MASK = "[REDACTED_CREDENTIAL]"
    private val keyValue = Regex("""(?i)\b(\w*(?:app_?key|api_?key|access_?token|secret|password)\w*)(\s*[:=]\s*"?)[^\s"&,;}]+""")
    private val authorization = Regex("""(?i)\b(authorization\s*[:=]\s*)(?:bearer\s+|basic\s+)?[^\s"&,;}]+""")
    private val bearer = Regex("""(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+""")

    fun redact(text: String): String = text
        .replace(keyValue) { "${it.groupValues[1]}${it.groupValues[2]}$MASK" }
        .replace(authorization) { "${it.groupValues[1]}$MASK" }
        .replace(bearer, "Bearer $MASK")
}

/** Posts redacted span events to the gateway. Telemetry never breaks driving: failures return false. */
class TraceClient(
    private val baseUrl: String,
    private val flavor: String,
    private val device: Device,
    private val sendPayload: Boolean,
    private val scrub: (String) -> String,
    private val post: suspend (url: String, jsonBody: String, headers: Map<String, String>) -> String,
    private val clock: () -> Long = System::currentTimeMillis,
) {
    /** What the contract allows of the device: OS version and model, nothing that names it. */
    data class Device(val osVersion: String, val model: String)

    fun event(span: Span): TraceEvent {
        val attributes = span.attributes + mapOf(
            Attr.SESSION_ID to JsonPrimitive(span.context.session.value),
            Attr.DEVICE_OS_VERSION to JsonPrimitive(device.osVersion),
            Attr.DEVICE_MODEL to JsonPrimitive(device.model),
        )
        val redacted = attributes.mapValues { (_, v) -> if (v.isString) JsonPrimitive(CredentialRedactor.redact(v.content)) else v }
        // Location and time stay out of `detail`: it has no sensitivity mark, so a viewer could not hide them there.
        val detail = redacted.filterKeys { !it.locationTime }.entries.sortedBy { it.key.key }.joinToString(" ") { "${it.key.key}=${it.value.content}" }
        return TraceEvent(
            traceId = span.context.trace.value,
            sessionId = span.context.session.value,
            eventType = "ON_DEVICE_${span.stage.name}",
            stage = span.stage.name,
            status = span.status.name,
            durationMs = (span.endMs - span.startMs).coerceAtLeast(0),
            metadata = mapOf(
                "stage_index" to JsonPrimitive(span.stage.ordinal + 1),
                "detail" to JsonPrimitive(detail),
                "device" to JsonPrimitive(flavor),
                "ts_ms" to JsonPrimitive(clock()),
            ),
            spanId = span.context.span.value,
            parentSpanId = span.context.parent?.value,
            name = span.stage.spanName,
            startMs = span.startMs,
            endMs = span.endMs,
            attributes = redacted.mapKeys { it.key.key },
            sensitivity = redacted.keys.filter { it.locationTime }.associate { it.key to LOCATION_TIME },
            payload = span.payload.takeIf { sendPayload && it.isNotEmpty() }
                ?.entries?.associate { it.key.key to CredentialRedactor.redact(scrub(it.value)) },
        )
    }

    suspend fun send(span: Span): Boolean = try {
        val body = json.encodeToString(TraceEvent.serializer(), event(span))
        withTimeoutOrNull(DEADLINE_MS) { post("$baseUrl/api/v1/trace-event", body, span.context.headers()) } != null
    } catch (e: Exception) {
        if (e is kotlinx.coroutines.CancellationException) throw e
        false
    }

    companion object {
        const val DEADLINE_MS = 5_000L
        private const val LOCATION_TIME = "location_time"

        @OptIn(ExperimentalSerializationApi::class)
        private val json = Json { encodeDefaults = true; explicitNulls = false }
    }
}
