package com.gemma4.ondevice.ai

/**
 * Deterministic briefings for when no model may or can answer: no retrieved context, offline, timeout, or empty
 * output. They state only the trigger's own data (minutes left, TMAP delay), never a fact about a place (ADR-015).
 */
class RuleFallbackEngine : AiInferenceEngine {
    override val id = "rule-fallback"

    override suspend fun generate(request: BriefingRequest): Briefing =
        Briefing(TtsTextSanitizer.sanitize(compose(request)), BriefingSource.RULE_FALLBACK, id)

    private fun compose(request: BriefingRequest): String {
        // The notice leads, so the 70-char cut drops the end of a long destination name rather than the notice.
        val notice = if (request.referenceChunks.isEmpty()) NO_EVIDENCE else null
        val fact = when (val trigger = request.trigger) {
            is BriefingTrigger.ArrivalCountdown -> "${request.destination.trim()} 도착 ${trigger.minutesLeft}분 전입니다"
            is BriefingTrigger.TrafficJam -> "전방 정체로 도착이 약 ${trigger.delayMinutes}분 늦어집니다"
            BriefingTrigger.EvCharging -> "배터리 충전이 필요합니다"
        }
        return listOfNotNull(notice, fact).joinToString(" ")
    }

    companion object {
        /** Spoken when retrieval found nothing: a notice, never a substitute fact (ADR-015). */
        const val NO_EVIDENCE = "관련 정보를 찾지 못했어요"

        /** H-T152-QAFAIL (A): central /qa failed with no offline answer. Said instead of an on-device answer with no source. */
        fun centralUnreachable(locale: AppLocale) =
            if (locale == AppLocale.EN) "I could not reach the central server, so I could not find an answer" else "중앙 서버에 연결하지 못해 답을 찾지 못했어요"
    }
}
