package com.gemma4.ondevice.ai

/** dedup ([once]) around cache -> engine -> cache store ([run]). */
class BriefingPipeline(
    private val engine: AiInferenceEngine,
    private val cache: LocalBriefingCache = LocalBriefingCache(),
    private val promptBuilder: PromptBuilder = PromptBuilder(),
    private val clock: () -> Long = System::currentTimeMillis,
    private val rules: AiInferenceEngine = RuleFallbackEngine(),
) {
    /**
     * The three-minute dedup around one automatic briefing. The window is claimed before [brief] starts, so a repeat
     * sends no evidence request (T-213); only [request]'s destination and trigger count. [brief] returns false when
     * it said nothing; then, or when it fails or is cancelled, the claim is given back. Returns the suppression of a
     * repeat, null when [brief] ran. A replay does not come through here.
     */
    suspend fun once(request: BriefingRequest, brief: suspend () -> Boolean): BriefingOutcome.Suppressed? {
        val claimedAt = clock()
        if (!promptBuilder.claim(request, claimedAt)) return BriefingOutcome.Suppressed(request.cacheKey)
        var spoken = false
        try {
            spoken = brief()
        } finally {
            if (!spoken) promptBuilder.release(request, claimedAt)
        }
        return null
    }

    suspend fun run(request: BriefingRequest): BriefingOutcome.Spoken {
        val startedAt = clock()
        cache.get(request.cacheKey)?.let {
            return BriefingOutcome.Spoken(it.copy(source = BriefingSource.CACHE, usage = null), clock() - startedAt)
        }
        // Without retrieved context a model has nothing to ground its words in, so rules give the not-found notice (ADR-015).
        val generated = if (request.referenceChunks.isEmpty()) rules.generate(request) else engine.generate(request)
        val briefing = if (generated.source == BriefingSource.ON_DEVICE_LLM) withoutPromises(generated, request) else generated
        if (briefing.source == BriefingSource.ON_DEVICE_LLM) cache.put(request.cacheKey, briefing)
        return BriefingOutcome.Spoken(briefing, clock() - startedAt)
    }

    /** The app cannot guide, book or call, so a model sentence promising that is dropped; nothing left means rules speak (T-070). */
    private suspend fun withoutPromises(briefing: Briefing, request: BriefingRequest): Briefing {
        val kept = withoutPromiseSentences(briefing.text.value)
        return if (kept.isEmpty()) rules.generate(request) else briefing.copy(text = TtsTextSanitizer.sanitize(kept))
    }
}
