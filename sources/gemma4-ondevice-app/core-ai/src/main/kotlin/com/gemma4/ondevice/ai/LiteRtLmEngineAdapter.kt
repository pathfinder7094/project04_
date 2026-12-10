package com.gemma4.ondevice.ai

import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File

/** One loaded LiteRT-LM conversation; the real implementation wraps the LiteRT-LM engine handle. */
fun interface LiteRtSession {
    suspend fun generate(prompt: String): String
}

/** Loads the model into memory. The prodFlip5 runtime implements this; it may throw, including OutOfMemoryError. */
fun interface LiteRtSessionLoader {
    suspend fun load(modelFile: File, maxTokens: Int): LiteRtSession
}

sealed interface ModelLoadState {
    data object NotLoaded : ModelLoadState
    data object Ready : ModelLoadState
    data class Unavailable(val reason: String) : ModelLoadState
}

/**
 * prodFlip5 engine: Gemma 4 E2B INT4 (`gemma-4-e2b-it.litertlm`) through LiteRT-LM on the Galaxy Z Flip 5.
 * The model is loaded once, on the first request, and kept for the process lifetime (the Application owns
 * this engine). A missing or empty model file, or any load failure, makes the engine Unavailable for good:
 * every request is answered by [fallback] and the multi-GB load is never retried on an 8GB device.
 */
class LiteRtLmEngineAdapter(
    modelDir: File,
    private val loader: LiteRtSessionLoader? = null,
    private val promptBuilder: PromptBuilder = PromptBuilder(),
    private val fallback: AiInferenceEngine = RuleFallbackEngine(),
) : AiInferenceEngine {
    override val id = "litert-lm:$MODEL_FILE"
    val modelFile = File(modelDir, MODEL_FILE)

    private val loadLock = Mutex()
    private var session: LiteRtSession? = null

    @Volatile
    var loadState: ModelLoadState = ModelLoadState.NotLoaded
        private set

    override suspend fun generate(request: BriefingRequest): Briefing {
        val active = loadOnce() ?: return fallback.generate(request)
        val text = try {
            TtsTextSanitizer.sanitize(active.generate(promptBuilder.build(request)))
        } catch (e: Exception) {
            if (e is kotlinx.coroutines.CancellationException) throw e
            return fallback.generate(request)
        }
        return if (text.value.isEmpty()) fallback.generate(request) else Briefing(text, BriefingSource.ON_DEVICE_LLM, id)
    }

    private suspend fun loadOnce(): LiteRtSession? = loadLock.withLock {
        if (loadState != ModelLoadState.NotLoaded) return@withLock session
        loadState = when {
            !modelFile.isFile -> ModelLoadState.Unavailable("model file missing: ${modelFile.path}")
            modelFile.length() == 0L -> ModelLoadState.Unavailable("model file empty: ${modelFile.path}")
            loader == null -> ModelLoadState.Unavailable("LiteRT-LM runtime not linked")
            else -> try {
                session = loader.load(modelFile, MAX_TOKENS)
                ModelLoadState.Ready
            } catch (e: Throwable) {
                // OutOfMemoryError is an Error, not an Exception: a failed multi-GB load must still degrade to rules.
                if (e is kotlinx.coroutines.CancellationException) throw e
                ModelLoadState.Unavailable("load failed: $e")
            }
        }
        session
    }

    companion object {
        const val MODEL_FILE = "gemma-4-e2b-it.litertlm"
        const val MAX_TOKENS = 128
    }
}
