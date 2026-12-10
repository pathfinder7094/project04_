package com.gemma4.ondevice

import com.gemma4.ondevice.ai.LiteRtLmEngineAdapter

/** prodFlip5 flavor: Galaxy Z Flip 5 with LiteRT-LM Gemma 4 E2B INT4 on the device. */
object FlavorConfig {
    const val FLAVOR = "prodFlip5"
    const val ENGINE = "litert"
    const val QA_READ_TIMEOUT_MS = 20_000
    const val SHOW_DEV_QA_PANEL = false
    const val TRACE_PAYLOAD = false
    const val MAX_TOKENS = LiteRtLmEngineAdapter.MAX_TOKENS
}
