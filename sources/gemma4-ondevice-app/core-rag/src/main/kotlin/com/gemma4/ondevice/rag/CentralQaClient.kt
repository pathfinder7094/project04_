package com.gemma4.ondevice.rag

import com.gemma4.ondevice.ai.Citation
import com.gemma4.ondevice.ai.EvidenceLinks
import com.gemma4.ondevice.ai.QaRequest
import com.gemma4.ondevice.ai.RefinedTemplate
import com.gemma4.ondevice.ai.withLinks
import kotlinx.coroutines.CancellationException
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.coroutines.withTimeoutOrNull
import java.io.IOException

sealed interface QaOutcome {
    data class Central(val template: RefinedTemplate, val modelVersion: String, val traceId: String, val latencyMs: Long, val corpusVersion: String? = null) : QaOutcome

    /** The central server searched and found nothing (`retrieval_status` `no_evidence`); there is no answer to show. */
    data class NoEvidence(val traceId: String, val latencyMs: Long) : QaOutcome

    /** The central server gave no usable answer; the caller answers on-device instead. */
    data class LocalFallback(val reason: String) : QaOutcome
}

/** Step 2 client for `POST /api/v1/qa` (OpenAPI v2.2.0, still reads v2.1.0 answers). It takes only a Zero-PII [QaRequest] and never throws. */
class CentralQaClient(
    private val baseUrl: String,
    private val deadlineMs: Long = DEADLINE_MS,
    private val post: suspend (url: String, jsonBody: String, headers: Map<String, String>) -> String,
) {
    suspend fun ask(request: QaRequest, headers: Map<String, String> = emptyMap()): QaOutcome = try {
        val response = json.decodeFromString(QaResponse.serializer(), withTimeoutOrNull(deadlineMs) { post("$baseUrl/api/v1/qa", QaRequest.serialize(request), headers) } ?: throw IOException("no answer within $deadlineMs ms"))
        if (response.retrievalStatus == "no_evidence") {
            QaOutcome.NoEvidence(response.traceId, response.latencyMs)
        } else if (response.answerSummary.isBlank()) {
            QaOutcome.LocalFallback("blank answer_summary")
        } else {
            QaOutcome.Central(
                RefinedTemplate(response.answerSummary, response.actionSteps, response.keyConditions, response.evidenceQuote, response.citations)
                    .withLinks(response.evidenceLinks),
                response.modelVersion,
                response.traceId,
                response.latencyMs,
                response.corpusVersion,
            )
        }
    } catch (e: Exception) {
        if (e is CancellationException) throw e
        QaOutcome.LocalFallback(e.toString().take(200))
    }

    /** 200 body of `POST /api/v1/qa`; v2.1.0 fields are required, v2.2.0 additions are optional, unknown fields are tolerated. */
    @Serializable
    private data class QaResponse(
        @SerialName("retrieval_status") val retrievalStatus: String? = null,
        @SerialName("answer_summary") val answerSummary: String,
        @SerialName("action_steps") val actionSteps: List<String>,
        @SerialName("key_conditions") val keyConditions: List<String>,
        @SerialName("evidence_quote") val evidenceQuote: String,
        val citations: List<Citation>,
        @SerialName("evidence_links") val evidenceLinks: EvidenceLinks? = null,
        @SerialName("model_version") val modelVersion: String,
        @SerialName("corpus_version") val corpusVersion: String? = null,
        @SerialName("trace_id") val traceId: String,
        @SerialName("latency_ms") val latencyMs: Long,
    )

    companion object {
        const val DEADLINE_MS = 20_000L
        private val json = Json { ignoreUnknownKeys = true }
    }
}
