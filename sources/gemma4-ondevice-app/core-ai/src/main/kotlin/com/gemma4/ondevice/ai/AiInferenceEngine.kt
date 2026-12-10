package com.gemma4.ondevice.ai

/**
 * The swap boundary for the on-device model runtime. A future Rust (UniFFI) engine implements
 * this interface and nothing above it changes. Implementations never throw: they return a
 * sanitized [Briefing], degrading to rules when the model is unavailable.
 */
interface AiInferenceEngine {
    val id: String

    suspend fun generate(request: BriefingRequest): Briefing
}

/** Transport seam so engines stay free of Android and testable offline. Throws on any network failure. */
fun interface JsonPost {
    suspend fun post(url: String, jsonBody: String): String
}
