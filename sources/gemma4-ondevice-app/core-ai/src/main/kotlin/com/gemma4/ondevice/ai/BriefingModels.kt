package com.gemma4.ondevice.ai

/** Why a briefing is requested. Each variant carries exactly the data its rule needs. */
sealed interface BriefingTrigger {
    val cacheKey: String

    data class ArrivalCountdown(val minutesLeft: Int) : BriefingTrigger {
        override val cacheKey get() = "arrival-$minutesLeft"
    }

    data class TrafficJam(val delayMinutes: Int) : BriefingTrigger {
        override val cacheKey get() = "traffic-$delayMinutes"
    }

    data object EvCharging : BriefingTrigger {
        override val cacheKey get() = "ev-charging"
    }
}

/** Driver preference that never leaves the device; it only shapes the local prompt. */
data class DriverProfileHint(val label: String, val drivesEv: Boolean)

data class BriefingRequest(
    val destination: String,
    val trigger: BriefingTrigger,
    val referenceChunks: List<String> = emptyList(),
    val profile: DriverProfileHint? = null,
) {
    /** Spacing, middle dots and letter case do not make a new destination, matching PoiDomainMapper. */
    val cacheKey: String get() = "${destination.filterNot { it.isWhitespace() || it == '·' }.lowercase()}|${trigger.cacheKey}"
}

enum class BriefingSource { ON_DEVICE_LLM, CACHE, RULE_FALLBACK }

/** Speakable text: at most its locale's [AppLocale.utteranceChars], no markdown or special symbols. Only [TtsTextSanitizer] and [toUtterances] build it. */
@JvmInline
value class TtsText internal constructor(val value: String)

/** Tokens the model reported for one briefing; absent where the engine does not count them (never a zero stand-in). */
data class TokenUsage(val input: Int, val output: Int)

data class Briefing(val text: TtsText, val source: BriefingSource, val engineId: String, val usage: TokenUsage? = null)

sealed interface BriefingOutcome {
    data class Spoken(val briefing: Briefing, val latencyMs: Long) : BriefingOutcome

    /** Same destination and trigger was briefed inside the dedup window. */
    data class Suppressed(val cacheKey: String) : BriefingOutcome
}
