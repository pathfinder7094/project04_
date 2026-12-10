package com.gemma4.ondevice

import com.gemma4.ondevice.ai.AppLocale
import com.gemma4.ondevice.ai.TranslationCall

/** T-151 MON-013/014: the logcat lines the QA monitor report counts. Codes and counts only, never a question, answer or translation. */
internal object MonitorLog {
    enum class Output { ANSWER, DESTINATION, COUNTDOWN }

    /** Raw question, answer or translation text for logcat: shown where span payloads are on (devEmulator), else only its length. */
    fun raw(text: String, trace: Boolean = FlavorConfig.TRACE_PAYLOAD): String = if (trace) text else "<${text.length} chars>"

    /** The gate's codes of a pass as `code:count,...`, or `none`; the trace attribute `translation.gate_reasons` holds the same text. */
    fun reasons(call: TranslationCall): String =
        call.lines.flatten().groupingBy { it.code }.eachCount().entries.joinToString(",") { "${it.key}:${it.value}" }.ifEmpty { "none" }

    fun translate(call: TranslationCall): String =
        "monitor translate layer=${call.layer.name.lowercase()} ms=${call.latencyMs} lines=${call.lines.size} refused=${call.lines.count { it.isNotEmpty() }} reasons=${reasons(call)}"

    fun voice(event: UtterancePlayer.Event): String = when (event) {
        is UtterancePlayer.ChainEnd -> "monitor voice end=${event.cause.name.lowercase()} read=${event.read} total=${event.total}"
        is UtterancePlayer.Held -> "monitor voice held=${event.outcome.name.lowercase()}"
    }

    /** An output for a [profile]: [voice] other than the profile language is the Korean fallback. */
    fun output(kind: Output, profile: AppLocale, voice: AppLocale) = "monitor output kind=${kind.name.lowercase()} profile=${profile.tag} voice=${voice.tag}"
}
