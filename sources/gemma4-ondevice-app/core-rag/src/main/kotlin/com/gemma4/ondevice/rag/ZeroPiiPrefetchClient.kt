package com.gemma4.ondevice.rag

import com.gemma4.ondevice.ai.Citation
import com.gemma4.ondevice.ai.DestinationMatch
import com.gemma4.ondevice.ai.MatchRule
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerialName
import kotlinx.serialization.json.Json
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.withTimeoutOrNull
import java.io.IOException

/** A public place name: the only value allowed to leave the device for retrieval. */
@JvmInline
value class PoiName private constructor(val value: String) {
    companion object {
        fun parse(raw: String): PoiName? = raw.trim().takeIf { it.isNotEmpty() && it.length <= 100 }?.let(::PoiName)
    }
}

/** Wire body of `POST /api/v1/prefetch`; the contract forbids any other key. [poiCategory] is sent only when the place index matched. */
@Serializable
data class PrefetchRequest(@SerialName("poi_name") val poiName: String, @SerialName("poi_category") val poiCategory: String? = null)

/** A related question the gateway backed with a real search (v2.2.0 `suggestions[]`). */
@Serializable
data class Suggestion(val question: String, val citations: List<Citation> = emptyList())

/**
 * v2.2.0 destination briefing: what the central LLM wrote from the matched passages, the checked related questions, and
 * the gateway's [match] that their `/api/v1/qa` requests carry back (v2.4.0).
 */
data class DestinationBriefing(val context: String?, val suggestions: List<Suggestion>, val match: DestinationMatch)

/** Outcome of `POST /api/v1/prefetch` (contract v2.1.0 `retrieval_status`). */
sealed interface PrefetchResult {
    /** Passages the gateway actually retrieved, in its order, with their sources. */
    sealed interface Evidence : PrefetchResult {
        val context: List<String>
        val citations: List<Citation>
    }

    data class Found(override val context: List<String>, override val citations: List<Citation>, val destination: DestinationBriefing? = null) : Evidence

    /** Found by the gateway's fixed re-search: one query rewrite or a TMAP POI lookup. */
    data class FoundAfterRetry(override val context: List<String>, override val citations: List<Citation>, val destination: DestinationBriefing? = null) : Evidence

    /** Nothing relevant in the RAG corpus or TMAP. */
    data object NoEvidence : PrefetchResult

    /** The gateway failed, timed out, or sent a body that is not a prefetch response. */
    data class Unavailable(val reason: String) : PrefetchResult
}

/**
 * Fetches the passages the gateway retrieved for a POI. The signature takes only a [PoiName], so profile or
 * location data cannot reach the request. A failure is [PrefetchResult.Unavailable], never substitute text (ADR-015).
 */
class ZeroPiiPrefetchClient(
    private val baseUrl: String,
    private val deadlineMs: Long = DEADLINE_MS,
    private val post: suspend (url: String, jsonBody: String, headers: Map<String, String>) -> String,
) {
    suspend fun prefetch(poi: PoiName, headers: Map<String, String> = emptyMap(), poiCategory: String? = null): PrefetchResult = try {
        val request = json.encodeToString(PrefetchRequest.serializer(), PrefetchRequest(poi.value, poiCategory))
        val body = withTimeoutOrNull(deadlineMs) { post("$baseUrl/api/v1/prefetch", request, headers) } ?: throw IOException("no prefetch within $deadlineMs ms")
        json.decodeFromString(PrefetchResponse.serializer(), body).toResult()
    } catch (e: Exception) {
        if (e is CancellationException) throw e
        PrefetchResult.Unavailable(e.toString().take(200))
    }

    /** 200 body of `POST /api/v1/prefetch`; `retrieval_status` is absent before contract v2.1.0. */
    @Serializable
    private data class PrefetchResponse(
        val context: List<String>,
        val citations: List<Citation> = emptyList(),
        @SerialName("retrieval_status") val retrievalStatus: String? = null,
        val match: DestinationMatch? = null,
        @SerialName("destination_context") val destinationContext: String? = null,
        val suggestions: List<Suggestion> = emptyList(),
    ) {
        /** Present only when the gateway took the v2.2.0 destination path (a category or entity match). */
        private val destination get() = match?.takeIf { it.rule != MatchRule.NONE }?.let { DestinationBriefing(destinationContext?.takeIf(String::isNotBlank), suggestions, it) }

        /** A status without passages is no evidence; a pre-2.1.0 body is judged by its context alone. */
        fun toResult(): PrefetchResult {
            val passages = context.filter { it.isNotBlank() }
            return when {
                passages.isEmpty() || retrievalStatus == "no_evidence" -> PrefetchResult.NoEvidence
                retrievalStatus == "found_after_retry" -> PrefetchResult.FoundAfterRetry(passages, citations, destination)
                else -> PrefetchResult.Found(passages, citations, destination)
            }
        }
    }

    companion object {
        const val DEADLINE_MS = 2_500L
        private val json = Json { ignoreUnknownKeys = true }

        fun serialize(poi: PoiName): String = json.encodeToString(PrefetchRequest.serializer(), PrefetchRequest(poi.value))
    }
}
