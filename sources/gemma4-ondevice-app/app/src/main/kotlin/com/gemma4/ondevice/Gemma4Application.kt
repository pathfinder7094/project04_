package com.gemma4.ondevice

import android.app.Application
import android.os.Build
import com.gemma4.ondevice.ai.AiInferenceEngine
import com.gemma4.ondevice.ai.BriefingPipeline
import com.gemma4.ondevice.ai.JsonPost
import com.gemma4.ondevice.ai.LiteRtLmEngineAdapter
import com.gemma4.ondevice.ai.OllamaInferenceEngine
import com.gemma4.ondevice.ai.OllamaTranslator
import com.gemma4.ondevice.ai.RuleQueryRewriter
import com.gemma4.ondevice.ai.TemplateLocalizer
import com.gemma4.ondevice.ai.Translator
import android.util.Log
import com.gemma4.ondevice.rag.CentralQaClient
import com.gemma4.ondevice.rag.OfflineFallbackStore
import com.gemma4.ondevice.rag.PoiDomainMapper
import com.gemma4.ondevice.rag.LocalProfileStore
import com.gemma4.ondevice.rag.PlaceIndexCache
import com.gemma4.ondevice.rag.SavedAnswerStore
import com.gemma4.ondevice.rag.ZeroPiiPrefetchClient
import com.gemma4.ondevice.telemetry.TraceClient
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.File
import java.io.IOException

/** Owns the LLM engine and drive session for the whole process, so fold/unfold never reloads them. */
class Gemma4Application : Application() {
    lateinit var drive: DriveController
        private set

    override fun onCreate() {
        super.onCreate()
        val apiBaseUrl = getString(R.string.api_base_url)
        val ollamaUrl = getString(R.string.ollama_url)
        val gatewayPost: suspend (String, String, Map<String, String>) -> String = { url, body, headers ->
            httpPostJson(url, body, readTimeoutMs = 5_000, headers = headers)
        }
        // gemma4:e2b measured ~31 s for a cold 18-token answer on the dev PC, so allow 45 s before falling back.
        val ollamaPost = JsonPost { url, body -> httpPostJson(url, body, readTimeoutMs = 45_000) }
        val engine: AiInferenceEngine = when (FlavorConfig.ENGINE) {
            "ollama" -> OllamaInferenceEngine(ollamaUrl, ollamaPost)
            else -> LiteRtLmEngineAdapter(File(filesDir, "models"))
        }
        // shortcut: prodFlip5 has no LiteRT-LM translation session yet, so en output stays Korean there; wire it with T-028.
        val translator = if (FlavorConfig.ENGINE == "ollama") OllamaTranslator(ollamaUrl, ollamaPost) else Translator.NONE
        val qaPost: suspend (String, String, Map<String, String>) -> String = { url, body, headers ->
            httpPostJson(url, body, readTimeoutMs = FlavorConfig.QA_READ_TIMEOUT_MS, headers = headers)
        }
        // H-T041 local metadata ships in assets and is read on-device only; a missing file leaves an empty table.
        val poiMapper = PoiDomainMapper.parse(readAsset("poi_domain_map.json"))
        val offlineAnswers = OfflineFallbackStore.parse(readAsset("offline_fallback_top50.json"))
        Log.i("Gemma4AI", "local metadata poi_domain_map=${poiMapper.size} offline_fallback=${offlineAnswers.size}")
        // ADR-017: bundled index on first run, then the gateway's latest; a failed refresh keeps the one in use.
        val placeIndex = PlaceIndexCache(File(filesDir, "place_index.json"), readAsset("place_category_index.json"))
        CoroutineScope(Dispatchers.IO).launch {
            val index = placeIndex.refresh(apiBaseUrl) { url, headers -> httpGet(url, headers) }
            Log.i("Gemma4AI", "place index v${index.version} corpus=${index.corpusVersion}")
        }
        val forcedOffline = OllamaInferenceEngine(ollamaUrl, { _, _ -> throw IOException("dev QA: forced offline") })
        val speaker = TtsSpeaker(this)
        // `drive` is assigned below; the player reports events only once a chain is read.
        val voice = UtterancePlayer(speaker) { Log.i("Gemma4AI", MonitorLog.voice(it)); drive.onVoice(it) }.also { speaker.onDone = it::onDone }
        drive = DriveController(
            app = this,
            pipeline = BriefingPipeline(engine),
            fallbackProbe = BriefingPipeline(forcedOffline),
            routeClient = GatewayRouteClient(apiBaseUrl, gatewayPost),
            prefetch = ZeroPiiPrefetchClient(apiBaseUrl, post = gatewayPost),
            // A destination briefing waits for the central LLM like a question does (prefetch alone keeps 2.5 s).
            destinationPrefetch = ZeroPiiPrefetchClient(apiBaseUrl, FlavorConfig.QA_READ_TIMEOUT_MS.toLong(), qaPost),
            placeIndex = placeIndex,
            telemetry = TraceClient(
                apiBaseUrl, FlavorConfig.FLAVOR, TraceClient.Device("${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})", Build.MODEL),
                sendPayload = FlavorConfig.TRACE_PAYLOAD, scrub = RuleQueryRewriter.Companion::scrubPii, post = gatewayPost,
            ),
            profiles = LocalProfileStore(),
            voice = voice,
            savedAnswers = SavedAnswerStore(File(filesDir, "saved_answers.json")),
            qa = CentralQaClient(apiBaseUrl, FlavorConfig.QA_READ_TIMEOUT_MS.toLong(), qaPost),
            rewriter = RuleQueryRewriter(translator),
            localizer = TemplateLocalizer(translator),
            poiMapper = poiMapper,
            offlineAnswers = offlineAnswers,
            engineId = engine.id,
        )
    }

    private fun readAsset(name: String): String =
        runCatching { assets.open(name).bufferedReader().use { it.readText() } }.getOrDefault("")
}
