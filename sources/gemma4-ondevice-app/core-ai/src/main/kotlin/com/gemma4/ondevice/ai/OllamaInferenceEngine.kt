package com.gemma4.ondevice.ai

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/**
 * Dev engine: PC Ollama `gemma4:e2b` reached from the emulator at 10.0.2.2. Any failure or an
 * empty answer degrades to [fallback], so callers always get a speakable briefing.
 */
class OllamaInferenceEngine(
    private val endpoint: String,
    private val transport: JsonPost,
    private val promptBuilder: PromptBuilder = PromptBuilder(),
    private val fallback: AiInferenceEngine = RuleFallbackEngine(),
    private val model: String = DEFAULT_MODEL,
) : AiInferenceEngine {
    override val id = "ollama:$model"

    override suspend fun generate(request: BriefingRequest): Briefing {
        val body = json.encodeToString(
            GenerateRequest.serializer(),
            GenerateRequest(model, promptBuilder.build(request), options = GenerateOptions()),
        )
        val (text, usage) = try {
            val response = json.decodeFromString(GenerateResponse.serializer(), transport.post(endpoint, body))
            // Only when Ollama sent both counts: a missing one is not a zero.
            TtsTextSanitizer.sanitize(response.response) to if (response.promptEvalCount != null && response.evalCount != null) TokenUsage(response.promptEvalCount, response.evalCount) else null
        } catch (e: Exception) {
            if (e is kotlinx.coroutines.CancellationException) throw e
            return fallback.generate(request)
        }
        return if (text.value.isEmpty()) fallback.generate(request) else Briefing(text, BriefingSource.ON_DEVICE_LLM, id, usage)
    }

    @Serializable
    internal data class GenerateRequest(
        val model: String,
        val prompt: String,
        val stream: Boolean = false,
        val think: Boolean = false,
        val options: GenerateOptions,
    )

    @Serializable
    internal data class GenerateOptions(val num_predict: Int = MAX_TOKENS, val temperature: Double = 0.3)

    @Serializable
    internal data class GenerateResponse(
        val response: String = "",
        @SerialName("prompt_eval_count") val promptEvalCount: Int? = null,
        @SerialName("eval_count") val evalCount: Int? = null,
    )

    companion object {
        const val DEFAULT_MODEL = "gemma4:e2b"
        const val MAX_TOKENS = 128
        internal val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }
    }
}
