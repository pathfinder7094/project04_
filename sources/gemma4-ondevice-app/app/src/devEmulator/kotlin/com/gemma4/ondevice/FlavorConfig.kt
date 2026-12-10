package com.gemma4.ondevice

import com.gemma4.ondevice.ai.OllamaInferenceEngine

/** devEmulator flavor: PC Ollama and the local gateway, both reached through the emulator host alias 10.0.2.2. */
object FlavorConfig {
    const val FLAVOR = "devEmulator"
    const val ENGINE = "ollama"
    // LAN qwen3:14b on CPU answered found in 41.7 s; the gateway allows one model call 180 s.
    const val QA_READ_TIMEOUT_MS = 200_000
    const val SHOW_DEV_QA_PANEL = true
    // The same switch sends scrubbed span payloads and keeps raw text in logcat; prodFlip5 has neither.
    const val TRACE_PAYLOAD = true
    const val MAX_TOKENS = OllamaInferenceEngine.MAX_TOKENS
}
