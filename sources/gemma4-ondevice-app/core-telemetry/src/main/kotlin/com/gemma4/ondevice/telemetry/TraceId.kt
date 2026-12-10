package com.gemma4.ondevice.telemetry

import java.util.UUID
import kotlin.random.Random

/** W3C trace id: 32 lowercase hex, never all zeros. The same value goes in `traceparent` and `X-Trace-Id`. */
@JvmInline
value class TraceId private constructor(val value: String) {
    companion object {
        private val PATTERN = Regex("^[0-9a-f]{32}$")

        fun parse(raw: String): TraceId? = raw.trim().takeIf { PATTERN.matches(it) && it.any { c -> c != '0' } }?.let(::TraceId)

        // A random UUID carries a version nibble, so it is never all zeros.
        fun mint(): TraceId = TraceId(UUID.randomUUID().toString().replace("-", ""))
    }
}

/** W3C span id: 16 lowercase hex, never all zeros. */
@JvmInline
value class SpanId private constructor(val value: String) {
    companion object {
        private val PATTERN = Regex("^[0-9a-f]{16}$")

        fun parse(raw: String): SpanId? = raw.trim().takeIf { PATTERN.matches(it) && it.any { c -> c != '0' } }?.let(::SpanId)

        fun mint(): SpanId {
            while (true) {
                val id = Random.nextLong()
                if (id != 0L) return SpanId("%016x".format(id))
            }
        }
    }
}

/** One drive (`X-Session-Id`, contract v2.5.0): random, never a person or device identifier. */
@JvmInline
value class SessionId private constructor(val value: String) {
    companion object {
        private val PATTERN = Regex("^[A-Za-z0-9._:-]{1,64}$")

        fun parse(raw: String): SessionId? = raw.trim().takeIf { PATTERN.matches(it) }?.let(::SessionId)

        // Re-rolled while the hex holds 10+ digits in a row: the gateway's PII mask reads such a run as a phone or resident number and would cut the id.
        fun mint(): SessionId {
            while (true) {
                val id = "drive-%016x".format(Random.nextLong())
                if (!LONG_DIGITS.containsMatchIn(id)) return SessionId(id)
            }
        }

        private val LONG_DIGITS = Regex("[0-9]{10,}")
    }
}

/** Where one span sits: its [session], its [trace] and its place in the tree. */
data class SpanContext(val session: SessionId, val trace: TraceId, val span: SpanId, val parent: SpanId?) {
    fun child() = SpanContext(session, trace, SpanId.mint(), parent = span)

    fun headers(): Map<String, String> = mapOf(
        "traceparent" to "00-${trace.value}-${span.value}-01",
        "X-Trace-Id" to trace.value,
        "X-Session-Id" to session.value,
    )

    companion object {
        fun root(session: SessionId) = SpanContext(session, TraceId.mint(), SpanId.mint(), parent = null)
    }
}
