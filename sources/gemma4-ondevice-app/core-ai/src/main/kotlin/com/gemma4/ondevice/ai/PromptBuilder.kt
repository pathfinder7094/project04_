package com.gemma4.ondevice.ai

import java.security.MessageDigest

/**
 * Builds the <=70-char Korean briefing prompt and suppresses repeats: the same destination and
 * trigger is briefed at most once per [dedupWindowMs].
 */
class PromptBuilder(private val dedupWindowMs: Long = THREE_MINUTES_MS) {
    private val lastBriefedAt = HashMap<String, Long>()

    /** Returns true and records [nowMs] when [request] may be briefed; false inside the window. */
    @Synchronized
    fun claim(request: BriefingRequest, nowMs: Long): Boolean {
        val last = lastBriefedAt[request.cacheKey]
        if (last != null && nowMs - last < dedupWindowMs) return false
        lastBriefedAt[request.cacheKey] = nowMs
        return true
    }

    /** Gives back the claim made at [claimedAtMs]; a newer claim of the same briefing stays. */
    @Synchronized
    fun release(request: BriefingRequest, claimedAtMs: Long) {
        lastBriefedAt.remove(request.cacheKey, claimedAtMs)
    }

    fun build(request: BriefingRequest): String = render(request, request.profile?.label)

    /** [build] with the profile label hidden, for a dev trace payload: the label is `LocalProfileStore` data. */
    fun buildMasked(request: BriefingRequest): String = render(request, request.profile?.let { MASKED_PROFILE })

    private fun render(request: BriefingRequest, profileLabel: String?): String = buildString {
        appendLine("너는 차량 내비게이션 음성 비서다.")
        appendLine("운전자에게 들려줄 한국어 구어체 한 문장을 ${AppLocale.KO.utteranceChars}자 이내로 말해라.")
        appendLine("특수기호, 마크다운, 이모지, 따옴표를 쓰지 마라.")
        appendLine("참고 정보에 없는 내용은 지어내지 마라. 목적지, 상황, 참고 정보만 사용해라.")
        appendLine("안내하겠습니다 같은 행동 약속을 하지 마라. 이 앱은 길 안내, 예약, 전화를 하지 않는다.")
        appendLine("목적지: ${request.destination}")
        appendLine("상황: ${describe(request.trigger)}")
        profileLabel?.let { appendLine("운전자 성향: $it") }
        request.referenceChunks.take(MAX_CHUNKS).forEach { appendLine("참고: $it") }
        append("브리핑:")
    }

    private fun describe(trigger: BriefingTrigger): String = when (trigger) {
        is BriefingTrigger.ArrivalCountdown -> "도착 ${trigger.minutesLeft}분 전"
        is BriefingTrigger.TrafficJam -> "전방 교통 정체로 약 ${trigger.delayMinutes}분 지연"
        BriefingTrigger.EvCharging -> "전기차 배터리 충전이 필요함"
    }

    companion object {
        const val THREE_MINUTES_MS = 3 * 60 * 1000L
        private const val MAX_CHUNKS = 3
        private const val MASKED_PROFILE = "[MASKED_PROFILE]"
        const val TEMPLATE_NAME = "briefing_ko"

        /** Bump when the instruction lines change; [TEMPLATE_HASH] shows a change whose bump was forgotten. */
        const val TEMPLATE_VERSION = 1

        /**
         * First 16 hex of SHA-256 over the template rendered with fixed placeholders. A rendered prompt is never hashed:
         * a hash over the few profile labels could be reversed.
         */
        val TEMPLATE_HASH: String by lazy {
            val placeholder = BriefingRequest("{destination}", BriefingTrigger.ArrivalCountdown(0), listOf("{chunk}"), DriverProfileHint("{profile}", false))
            MessageDigest.getInstance("SHA-256").digest(PromptBuilder().build(placeholder).toByteArray()).joinToString("") { "%02x".format(it) }.take(16)
        }
    }
}
