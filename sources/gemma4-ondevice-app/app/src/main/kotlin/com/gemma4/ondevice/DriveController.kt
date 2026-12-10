package com.gemma4.ondevice

import android.app.Application
import android.content.Intent
import android.util.Log
import androidx.core.content.ContextCompat
import com.gemma4.ondevice.ai.Briefing
import com.gemma4.ondevice.ai.BriefingPipeline
import com.gemma4.ondevice.ai.BriefingRequest
import com.gemma4.ondevice.ai.BriefingSource
import com.gemma4.ondevice.ai.BriefingTrigger
import com.gemma4.ondevice.ai.DriverProfileHint
import com.gemma4.ondevice.ai.AppLocale
import com.gemma4.ondevice.ai.DomainTag
import com.gemma4.ondevice.ai.MatchRule
import com.gemma4.ondevice.ai.NamedLines
import com.gemma4.ondevice.ai.RefinedTemplate
import com.gemma4.ondevice.ai.RuleFallbackEngine
import com.gemma4.ondevice.ai.QueryRewriter
import com.gemma4.ondevice.ai.RewriteInput
import com.gemma4.ondevice.ai.SuggestedQuestion
import com.gemma4.ondevice.ai.TemplateLocalizer
import com.gemma4.ondevice.ai.TwoLayerOutput
import com.gemma4.ondevice.ai.toTwoLayer
import com.gemma4.ondevice.ai.withoutLinesNaming
import com.gemma4.ondevice.rag.CentralQaClient
import com.gemma4.ondevice.rag.LocalProfile
import com.gemma4.ondevice.rag.LocalProfileStore
import com.gemma4.ondevice.rag.OfflineFallbackStore
import com.gemma4.ondevice.rag.PoiDomainMapper
import com.gemma4.ondevice.rag.PoiMatch
import com.gemma4.ondevice.rag.PoiName
import com.gemma4.ondevice.rag.PrefetchResult
import com.gemma4.ondevice.rag.QaOutcome
import com.gemma4.ondevice.rag.PlaceIndexCache
import com.gemma4.ondevice.rag.PlaceMatch
import com.gemma4.ondevice.ai.QaRequest
import com.gemma4.ondevice.rag.SavedAnswer
import com.gemma4.ondevice.rag.SavedAnswerStore
import com.gemma4.ondevice.rag.ZeroPiiPrefetchClient
import com.gemma4.ondevice.ai.PromptBuilder
import com.gemma4.ondevice.ai.TranslationCall
import com.gemma4.ondevice.telemetry.TraceClient
import com.gemma4.ondevice.telemetry.SessionId
import com.gemma4.ondevice.telemetry.Span
import com.gemma4.ondevice.telemetry.SpanContext
import com.gemma4.ondevice.telemetry.TraceStage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.UUID

sealed interface CardState {
    val title: String

    data class Loading(override val title: String, val message: String = "온디바이스 모델이 브리핑을 준비하고 있어요") : CardState
    /** An on-device briefing; [text] is what the card shows, the English card line for an `en` profile when it passes. */
    data class Shown(override val title: String, val briefing: Briefing, val latencyMs: Long, val text: String = briefing.text.value) : CardState

    /** The central server searched and found nothing (`no_evidence`): no action card, only this notice. */
    data class NoEvidence(override val title: String, val text: String, val locale: AppLocale) : CardState

    /** Step 3 two-layer delivery of a `refined_template`: Layer 1 spoken, Layer 2 on screen; [answer] is what the archive keeps. */
    data class ActionCard(override val title: String, val output: TwoLayerOutput, val answer: SavedAnswer, val locale: AppLocale, val openEvidence: Boolean = false) : CardState

    /** `destination_briefing` (ADR-018): the spoken chain, the [body] the card shows, its sources in [answer], and up to three checked related questions. */
    data class Destination(override val title: String, val chain: List<String>, val body: String, val answer: SavedAnswer, val questions: List<SuggestedQuestion>, val locale: AppLocale) : CardState

    /** Dev QA (T-139): one utterance of the human review `tts` set, spoken exactly as written. */
    data class Review(override val title: String, val text: String, val locale: AppLocale) : CardState
}

data class DashboardState(
    val drive: DriveState? = null,
    val card: CardState? = null,
    /** This trip's destination card, kept so any later card can go back to its related questions (T-096). */
    val destination: CardState.Destination? = null,
    val profile: LocalProfile,
    val profiles: List<LocalProfile>,
    val engineId: String,
)

class DriveController(
    private val app: Application,
    private val pipeline: BriefingPipeline,
    private val fallbackProbe: BriefingPipeline,
    private val routeClient: GatewayRouteClient,
    private val prefetch: ZeroPiiPrefetchClient,
    private val destinationPrefetch: ZeroPiiPrefetchClient,
    private val placeIndex: PlaceIndexCache,
    private val telemetry: TraceClient,
    private val profiles: LocalProfileStore,
    private val voice: UtterancePlayer,
    private val savedAnswers: SavedAnswerStore,
    private val qa: CentralQaClient,
    private val rewriter: QueryRewriter,
    private val localizer: TemplateLocalizer,
    private val poiMapper: PoiDomainMapper,
    private val offlineAnswers: OfflineFallbackStore,
    engineId: String,
) {
    private val scope = MainScope()
    private var ticker: Job? = null
    private val pendingQuestion = LatestRequest(scope)
    private val pendingDestination = LatestRequest(scope)
    private var suggestionScope: SuggestionScope? = null

    /** This trip's place index match, kept even when the destination briefing finds nothing, for the passenger's questions. */
    @Volatile private var tripPlace: Pair<SessionId, PlaceMatch>? = null
    private val suggestions = SuggestionPrefetcher(scope) { q ->
        val drive = _state.value.drive
        val checkedIn = suggestionScope
        if (drive == null || checkedIn == null) {
            QaOutcome.LocalFallback("no destination match")
        } else {
            // The destination flow's root is closed by now; its related-question calls still hang under it.
            tracedStage(TraceStage.CENTRAL_QA, checkedIn.root.child(), System::currentTimeMillis, ::emit, { qa.ask(checkedIn.request(q), it.headers()) }) { outcome, ms -> TraceFacts.centralQa(outcome, ms) }
        }
    }

    /** Related-question answers fetched ahead of time, keyed by question. */
    val prefetchedAnswers: StateFlow<Map<String, QaOutcome>> = suggestions.answers
    private var lastRequest: BriefingRequest? = null

    /** Korean answer summaries already delivered on this device, for follow-up `query_rewriting`. Never sent. */
    private val deliveredSummaries = ArrayDeque<String>()
    private val _state = MutableStateFlow(DashboardState(profile = profiles.selected, profiles = profiles.profiles, engineId = engineId))
    val state: StateFlow<DashboardState> = _state.asStateFlow()

    /** The bottom voice bar; it keeps playing while the evidence modal opens, swipes and closes. */
    val voiceState: StateFlow<UtterancePlayer.State> = voice.state

    private val _saved = MutableStateFlow(emptyList<SavedAnswer>())
    val saved: StateFlow<List<SavedAnswer>> = _saved.asStateFlow()

    init {
        scope.launch(Dispatchers.IO) { _saved.value = savedAnswers.all() }
    }

    fun selectProfile(id: String) {
        profiles.select(id)
        _state.update { it.copy(profile = profiles.selected) }
    }

    fun startDrive(start: String, end: String) {
        val cleanStart = start.trim()
        val cleanEnd = end.trim()
        if (PoiName.parse(cleanEnd) == null) return
        val session = SessionId.mint()
        pendingQuestion.cancel()
        pendingDestination.cancel()
        suggestions.cancel()
        suggestionScope = null
        tripPlace = null
        voice.skipResume()
        voice.rearmCountdowns(Int.MAX_VALUE)
        _state.update {
            it.copy(
                drive = DriveState(DriveSimulation.planRoute(cleanStart, cleanEnd), sessionId = session),
                card = null,
                destination = null,
            )
        }
        Log.i(TAG, "drive started session_id=${session.value} route=$cleanStart->$cleanEnd")
        scope.launch(Dispatchers.IO) {
            // The route call is a trace of its own: it has no question or briefing to hang under.
            val routeContext = SpanContext.root(session)
            val routeStarted = System.currentTimeMillis()
            val remoteRoute = tracedStage(TraceStage.ROUTE, routeContext, System::currentTimeMillis, ::emit, { routeClient.fetchRoute(cleanStart, cleanEnd, it.headers()) }) { route, _ ->
                TraceFacts.route(cleanStart, cleanEnd, TraceFacts.timeLocal(routeStarted), route?.path)
            }
            if (remoteRoute != null) {
                _state.update { it.copy(drive = DriveSimulation.applyRemoteRoute(it.drive, session, remoteRoute)) }
            }
            val index = placeIndex.current()
            val match = index.match(cleanEnd, remoteRoute?.endPoi)
            Log.i(TAG, "destination match trace_id=${routeContext.trace.value} end_poi=${remoteRoute?.endPoi} -> ${match ?: "none (v2.1.0 briefing)"}")
            tripPlace = match?.let { session to it }
            if (match != null) {
                val words = index.destinationWords(listOfNotNull(match.poiName, remoteRoute?.endPoi?.name))
                val flow = newFlow(session, cleanEnd)
                pendingDestination.launch { briefDestination(flow, cleanEnd, match, words, index::categoryLabel) }
            }
        }
        ContextCompat.startForegroundService(app, Intent(app, BriefingForegroundService::class.java))
        ticker?.cancel()
        ticker = scope.launch {
            while (isActive) {
                delay(1_000)
                val drive = _state.value.drive ?: break
                applyStep(DriveSimulation.advance(drive, SIM_SECONDS_PER_TICK))
                if (_state.value.drive?.arrived == true) {
                    voice.skipResume()
                    break
                }
            }
            app.stopService(Intent(app, BriefingForegroundService::class.java))
        }
    }

    fun stopDrive() {
        ticker?.cancel()
        voice.skipResume()
        pendingQuestion.cancel()
        pendingDestination.cancel()
        suggestions.cancel()
        app.stopService(Intent(app, BriefingForegroundService::class.java))
        _state.update { it.copy(drive = null, card = null, destination = null) }
    }

    fun jumpTo(minutesLeft: Int) {
        val drive = _state.value.drive ?: return
        voice.rearmCountdowns(minutesLeft)
        applyStep(DriveSimulation.jumpTo(drive, minutesLeft))
    }

    fun trafficJam() {
        val drive = _state.value.drive ?: return
        _state.update { it.copy(drive = DriveSimulation.addDelay(drive, TRAFFIC_DELAY_MIN * 60)) }
        brief(BriefingTrigger.TrafficJam(TRAFFIC_DELAY_MIN), if (profiles.selected.locale == AppLocale.EN) "Traffic delay briefing" else "교통 정체 브리핑")
    }

    fun replayLast() {
        val request = lastRequest ?: return
        replay("캐시 HIT 재생", request, pipeline)
    }

    fun fallbackTest() {
        val request = buildRequest(BriefingTrigger.ArrivalCountdown(10), chunks = emptyList()) ?: return
        replay("폴백 테스트 (오프라인 강제)", request, fallbackProbe)
    }

    /**
     * Follow-up question: Step 1 rewrite (Zero-PII, en→ko, local POI → poi_category/domain_tag) → Step 2 central
     * `POST /api/v1/qa` → Step 3 localized two-layer card. When the central server cannot answer, a matching
     * offline top-50 answer comes first, otherwise the passenger hears that the server could not be reached.
     */
    fun ask(question: String) {
        val utterance = question.trim().ifEmpty { return }
        val drive = _state.value.drive ?: return
        val locale = profiles.selected.locale
        val poi = followUpPlace(drive)
        val title = if (locale == AppLocale.EN) "Follow-up answer" else "후속 질문 답변"
        val flow = newFlow(drive.sessionId, drive.route.end)
        // The dev central host answers one request at a time, so a passenger's question goes before prefetching (T-058).
        suggestions.cancel()
        pendingQuestion.launch {
            runFlow(flow, locale) {
                _state.update { it.copy(card = CardState.Loading(title, if (locale == AppLocale.EN) "The central server is looking for an answer" else "중앙 서버가 답변을 찾고 있어요")) }
                val started = System.currentTimeMillis()
                val rewrite = rewriter.rewrite(RewriteInput(utterance, poi?.poiCategory, poi?.domainTag, deliveredSummaries.toList(), locale))
                flow.emit(TraceStage.QUERY_REWRITE, startMs = started, endMs = System.currentTimeMillis(), facts = TraceFacts.queryRewrite(utterance, rewrite))
                val (request, namedWords) = rewrite.request.inTrip(suggestionScope)
                val outcome = flow.stage(TraceStage.CENTRAL_QA, call = { qa.ask(request, it.headers()) }, facts = { answer, ms -> TraceFacts.centralQa(answer, ms) })
                show(outcome, flow, title, utterance, request, poi?.poiName, locale, started, openEvidence = false, namedWords)
            }
        }
    }

    /**
     * A related question picked by button; voice selection on the Flip 5 (T-060) calls the same function. A prefetched
     * answer shows at once, otherwise the same scoped request goes out now; either way the evidence modal opens.
     */
    fun selectSuggestion(picked: SuggestedQuestion) {
        val drive = _state.value.drive ?: return
        val question = picked.original
        val checkedIn = suggestionScope ?: return ask(picked.shown)
        val locale = profiles.selected.locale
        val title = if (locale == AppLocale.EN) "Related answer" else "연관 질문 답변"
        val ready = question in suggestions.answers.value
        // A pick is a trace of its own; the prefetch call that answered it hangs under the destination's trace.
        val flow = newFlow(drive.sessionId, drive.route.end)
        pendingQuestion.launch {
            runFlow(flow, locale) {
                _state.update { it.copy(card = CardState.Loading(title, if (locale == AppLocale.EN) "The central server is looking for an answer" else "중앙 서버가 답변을 찾고 있어요")) }
                val started = System.currentTimeMillis()
                val request = checkedIn.request(question)
                Log.i(TAG, "suggestion picked trace_id=${flow.root.trace.value} prefetched=$ready q=${MonitorLog.raw(question)} shown=${MonitorLog.raw(picked.shown)}")
                show(suggestions.answer(question), flow, title, picked.shown, request, checkedIn.place.entity, locale, started, openEvidence = true, checkedIn.namedWords)
            }
        }
    }

    private suspend fun show(
        outcome: QaOutcome, flow: TraceFlow, title: String, utterance: String, request: QaRequest, poiName: String?,
        locale: AppLocale, started: Long, openEvidence: Boolean, namedWords: List<String> = emptyList(),
    ) {
        _state.value.drive ?: return
        when (outcome) {
            is QaOutcome.Central -> {
                deliver(flow, title, utterance, outcome.template, locale, started, outcome.modelVersion, outcome.corpusVersion, openEvidence, namedWords) { "${if (locale == AppLocale.EN) "Central" else "중앙"} ${outcome.modelVersion} · $it ms" }
            }
            is QaOutcome.NoEvidence -> {
                val text = if (locale == AppLocale.EN) NO_EVIDENCE_EN else RuleFallbackEngine.NO_EVIDENCE
                voice.start(listOf(text), locale, flow.tag())
                Log.i(TAG, "qa no_evidence trace_id=${flow.root.trace.value} locale=${locale.tag}")
                _state.update { it.copy(card = CardState.NoEvidence(title, text, locale)) }
                flow.delivered(null, locale, null)
            }
            is QaOutcome.LocalFallback -> {
                // T-168: matched on the words asked now; the joined history would match the last answer again.
                val offline = offlineAnswers.lookup(request.domainTag, poiName, request.question ?: request.query)
                Log.w(TAG, "central qa unavailable trace_id=${flow.root.trace.value} reason=${MonitorLog.raw(outcome.reason)}; offline=${offline?.docId ?: "none"}")
                if (offline != null) {
                    flow.emit(TraceStage.CACHE_LOOKUP, facts = TraceFacts.offlineAnswer())
                    deliver(flow, title, utterance, offline.toRefinedTemplate(), locale, started, modelVersion = null, corpusVersion = null, openEvidence) { "${if (locale == AppLocale.EN) "Offline fallback" else "오프라인 폴백"} · ${offline.docId} · $it ms" }
                } else {
                    // H-T152-QAFAIL (A): no on-device answer here; it had no source and could miss the question entirely (T-112 live).
                    val text = RuleFallbackEngine.centralUnreachable(locale)
                    voice.start(listOf(text), locale, flow.tag())
                    _state.update { it.copy(card = CardState.NoEvidence(title, text, locale)) }
                    flow.delivered(null, locale, null)
                }
            }
        }
    }

    private suspend fun deliver(
        flow: TraceFlow, title: String, question: String, template: RefinedTemplate, locale: AppLocale, started: Long,
        modelVersion: String?, corpusVersion: String?, openEvidence: Boolean, namedWords: List<String> = emptyList(), label: (Long) -> String,
    ) {
        val traceId = flow.root.trace.value
        val checked = template.withoutLinesNaming(namedWords)
        if (namedWords.isNotEmpty()) Log.i(TAG, "category answer name check trace_id=$traceId evidence_only=${checked is NamedLines.EvidenceOnly} dropped=${(checked as? NamedLines.Answer)?.dropped ?: "all"}")
        val output = when (checked) {
            is NamedLines.Answer -> localizer.toTwoLayer(checked.template, locale).also {
                reportTranslations(flow, it.calls)
                Log.i(TAG, MonitorLog.output(MonitorLog.Output.ANSWER, locale, it.locale))
                deliveredSummaries.addLast(checked.template.answerSummary)
                if (deliveredSummaries.size > MAX_DELIVERED) deliveredSummaries.removeFirst()
            }
            // The summary named the destination: nothing is spoken, and the modal shows the evidence under a notice (summaryLine).
            is NamedLines.EvidenceOnly -> TwoLayerOutput(emptyList(), checked.template, locale)
        }
        val utterances = output.layer1.map { it.value }
        voice.start(utterances, output.locale, flow.tag())
        val now = System.currentTimeMillis()
        val answer = SavedAnswer(UUID.randomUUID().toString(), question, output.layer2, output.locale, label(now - started), traceId, now, modelVersion, corpusVersion, evidenceOnly = checked is NamedLines.EvidenceOnly)
        Log.i(TAG, "qa card trace_id=$traceId source=${answer.sourceLabel} locale=${output.locale.tag} excerpts=${template.citations.count { it.excerpt != null }}/${template.citations.size} links=${template.evidenceLinks != null} layer1=${utterances.joinToString(" | ") { MonitorLog.raw(it) }}")
        _state.update { it.copy(card = CardState.ActionCard(title, output, answer, locale, openEvidence)) }
        flow.delivered(MonitorLog.Output.ANSWER, locale, output.locale)
    }

    /**
     * Destination briefing (ADR-018): the matched name and category go to prefetch (Zero-PII), the central LLM's context
     * is read as a chain with its related questions, and their answers are fetched ahead one by one.
     */
    private suspend fun briefDestination(flow: TraceFlow, destination: String, match: PlaceMatch, destinationWords: List<String>, categoryLabel: (String) -> String?) {
        val locale = profiles.selected.locale
        runFlow(flow, locale) {
            val traceId = flow.root.trace.value
            val title = if (locale == AppLocale.EN) "Destination briefing" else "목적지 브리핑"
            val loading = CardState.Loading(title, if (locale == AppLocale.EN) "Looking up information about the destination" else "목적지와 관련된 정보를 찾고 있어요")
            _state.update { if (it.card == null) it.copy(card = loading) else it }
            val poi = PoiName.parse(match.poiName) ?: return@runFlow
            val started = System.currentTimeMillis()
            val result = flow.stage(TraceStage.RAG_PREFETCH, call = { destinationPrefetch.prefetch(poi, it.headers(), match.poiCategory) }, facts = { r, ms -> TraceFacts.prefetch(r, ms, destinationOf(r)?.context) })
            val ms = System.currentTimeMillis() - started
            fun replaceLoading(card: CardState?) = _state.update { if (it.card === loading) it.copy(card = card) else it }
            fun mayShow(card: CardState?) = card === loading || destinationMayReplace(card, pendingQuestion.isActive)
            fun show(card: CardState) = _state.update { if (mayShow(it.card)) it.copy(card = card) else it }
            val evidence = result as? PrefetchResult.Evidence
            val briefing = destinationOf(result)
            if (result is PrefetchResult.NoEvidence) {
                val text = if (locale == AppLocale.EN) NO_EVIDENCE_EN else RuleFallbackEngine.NO_EVIDENCE
                if (!mayShow(_state.value.card)) return@runFlow
                voice.startWhenFree(listOf(text), locale, flow.tag())
                show(CardState.NoEvidence(title, text, locale))
                return@runFlow flow.delivered(null, locale, null)
            }
            val context = briefing?.context
            // A category match drops a context that names the destination (gateway T-077); checked questions still deserve the card.
            if (evidence == null || briefing == null || (context == null && briefing.suggestions.isEmpty())) {
                Log.w(TAG, "destination briefing skipped trace_id=$traceId result=${result::class.simpleName} citations=${evidence?.citations?.size ?: 0} matched=${briefing?.match ?: match.poiCategory} context=${briefing?.context != null} suggestions=${briefing?.suggestions?.size ?: 0}")
                return@runFlow replaceLoading(null)
            }
            val questions = briefing.suggestions.map { it.question }.take(MAX_SUGGESTIONS)
            val template = RefinedTemplate(context.orEmpty(), emptyList(), emptyList(), "", evidence.citations)
            // v2.4.1: by the gateway's rule, a category context is what to know at that kind of place, not about this destination.
            val category = briefing.match.takeIf { it.rule == MatchRule.CATEGORY }?.let { (it.poiCategory ?: match.poiCategory).let { key -> categoryLabel(key) ?: key } }
            // Set before the card may be held back: the trip's own questions use this scope even when no card shows (T-212).
            suggestionScope = SuggestionScope(match, briefing.match, destinationWords, flow.root)
            val localized = localizer.destination(destination, template, questions, locale, category)
            reportTranslations(flow, localized.calls)
            Log.i(TAG, MonitorLog.output(MonitorLog.Output.DESTINATION, locale, localized.locale))
            val chain = localized.chain.map { it.value }
            if (!mayShow(_state.value.card)) {
                Log.i(TAG, "destination card held back: the passenger's question is on screen trace_id=$traceId")
                return@runFlow
            }
            voice.startWhenFree(chain, localized.locale, flow.tag())
            val en = locale == AppLocale.EN
            val label = if (category != null) "${if (en) "Central category guide" else "중앙 업종 안내"} · $category · $ms ms" else "${if (en) "Central destination context" else "중앙 목적지 컨텍스트"} · ${briefing.match.entity ?: match.entity ?: match.poiCategory} · $ms ms"
            val answer = SavedAnswer(UUID.randomUUID().toString(), "$title · $destination", localized.layer2, localized.locale, label, traceId, System.currentTimeMillis())
            Log.i(TAG, "destination questions trace_id=$traceId locale=${localized.locale.tag} ${localized.questions.joinToString(" | ") { "${MonitorLog.raw(it.original)} -> ${MonitorLog.raw(it.shown)}" }}")
            Log.i(TAG, "destination card trace_id=$traceId ms=$ms locale=${localized.locale.tag} excerpts=${evidence.citations.count { it.excerpt != null }}/${evidence.citations.size} chain=${chain.joinToString(" | ") { MonitorLog.raw(it) }}")
            val card = CardState.Destination(title, chain, localized.guide.joinToString(" ") { it.value }, answer, localized.questions, locale)
            _state.update { if (mayShow(it.card)) it.copy(card = card, destination = card) else it.copy(destination = card) }
            suggestions.start(questions)
            flow.delivered(MonitorLog.Output.DESTINATION, locale, localized.locale)
        }
    }

    private fun destinationOf(result: PrefetchResult) = (result as? PrefetchResult.Found)?.destination ?: (result as? PrefetchResult.FoundAfterRetry)?.destination

    /** Keeps [answer] in the on-device archive only; nothing is sent. */
    fun save(answer: SavedAnswer) {
        scope.launch(Dispatchers.IO) { _saved.value = savedAnswers.save(answer) }
    }

    fun deleteSaved(id: String) {
        scope.launch(Dispatchers.IO) { _saved.value = savedAnswers.delete(id) }
    }

    /**
     * Back to this trip's destination card from any later card: its related questions can be picked again, and kept
     * answers open without asking. The voice bar holds the briefing chain without speaking until Play.
     */
    fun backToDestination() {
        val card = _state.value.destination ?: return
        pendingQuestion.cancel()
        voice.load(card.chain, card.answer.voiceLocale)
        Log.i(TAG, "back to destination card trace_id=${card.answer.traceId} kept=${suggestions.answers.value.keys.size}/${card.questions.size}")
        _state.update { it.copy(card = card) }
    }

    /**
     * Shows a saved answer again as an action card; the voice bar holds it without speaking until Play. This trip's
     * own destination briefing reopens as its destination card, buttons included; one from an earlier trip has no
     * questions to pick, because its related questions and their scope ended with that trip.
     */
    fun reopen(answer: SavedAnswer) {
        if (answer.id == _state.value.destination?.answer?.id) return backToDestination()
        pendingQuestion.cancel()
        val locale = profiles.selected.locale
        val output = answer.template.toTwoLayer(answer.voiceLocale)
        voice.load(output.layer1.map { it.value }, output.locale)
        Log.i(TAG, "saved answer reopened trace_id=${answer.traceId}")
        _state.update { it.copy(card = CardState.ActionCard(if (locale == AppLocale.EN) "Saved answer" else "보관한 답변", output, answer, locale)) }
    }

    /** Dev QA: asks a fixed question for the destination's domain, in the profile language, through the real Step 1-3 path. */
    fun askSampleQuestion() {
        val corporate = _state.value.drive?.let { followUpPlace(it)?.domainTag } == DomainTag.CORPORATE_DART
        val en = profiles.selected.locale == AppLocale.EN
        ask(
            when {
                corporate && en -> "What are the main business segments of HMM?"
                corporate -> "이 회사의 주요 사업 부문은 무엇인가요?"
                en -> "What documents do I need to open a bank account as a foreigner?"
                else -> "외국인 계좌 개설에 필요한 서류는 무엇인가요?"
            },
        )
    }

    fun playVoice() { voice.play() }

    fun stopVoice() = voice.stop()

    fun speakAgain() { voice.replay() }

    /** Dev QA (T-139): puts one human review item on screen and speaks it as written, so Play again repeats what the reviewer judges. */
    fun speakForReview(text: String, locale: AppLocale) {
        voice.start(listOf(text), locale)
        _state.update { it.copy(card = CardState.Review(if (locale == AppLocale.EN) "Review utterance" else "검수 발화", text, locale)) }
    }

    fun dismissCard() {
        pendingQuestion.cancel()
        pendingDestination.cancel()
        _state.update { it.copy(card = null) }
    }

    private fun followUpPlace(drive: DriveState) = followUpPoi(tripPlace?.takeIf { it.first == drive.sessionId }?.second, poiMapper.match(drive.route.end))

    private fun applyStep(step: Step) {
        _state.update { it.copy(drive = step.state) }
        step.countdownMinutes?.let { brief(BriefingTrigger.ArrivalCountdown(it), if (profiles.selected.locale == AppLocale.EN) "Arriving in $it min" else "도착 ${it}분 전 브리핑") }
    }

    private fun buildRequest(trigger: BriefingTrigger, chunks: List<String>): BriefingRequest? {
        val end = _state.value.drive?.route?.end ?: return null
        val profile = profiles.selected
        return BriefingRequest(end, trigger, chunks, DriverProfileHint(profile.label, profile.drivesEv))
    }

    private fun brief(trigger: BriefingTrigger, title: String) {
        val drive = _state.value.drive ?: return
        val flow = newFlow(drive.sessionId, drive.route.end)
        scope.launch { briefNow(trigger, title, flow) }
    }

    private suspend fun briefNow(trigger: BriefingTrigger, title: String, flow: TraceFlow) = runFlow(flow, profiles.selected.locale) {
        val drive = _state.value.drive ?: return@runFlow
        val poi = PoiName.parse(drive.route.end) ?: return@runFlow
        // Destination and trigger make the dedup key, so a repeat stops here, before any request leaves (T-213).
        val key = buildRequest(trigger, chunks = emptyList()) ?: return@runFlow
        val checked = System.currentTimeMillis()
        val repeat = pipeline.once(key) {
            flow.emit(TraceStage.DEDUP_CHECK, startMs = checked, endMs = checked, facts = TraceFacts.dedup(suppressed = false))
            showAutomatic(if (profiles.selected.locale == AppLocale.EN) CardState.Loading(title, "The on-device model is preparing a briefing") else CardState.Loading(title))
            val result = flow.stage(TraceStage.RAG_PREFETCH, call = { prefetch.prefetch(poi, it.headers()) }, facts = { r, ms -> TraceFacts.prefetch(r, ms, destinationContext = null) })
            val chunks = (result as? PrefetchResult.Evidence)?.context.orEmpty()
            // The drive ended or changed while the evidence was on its way: nothing is said, and the claim goes back.
            val request = buildRequest(trigger, chunks)?.takeIf { it.cacheKey == key.cacheKey } ?: return@once false
            execute(flow, title, request, pipeline, replay = false)
            true
        } ?: return@runFlow
        // A repeat is internal: the trace and the log say so, and the screen keeps what it shows (T-213).
        flow.emit(TraceStage.DEDUP_CHECK, startMs = checked, endMs = System.currentTimeMillis(), facts = TraceFacts.dedup(suppressed = true))
        Log.i(TAG, "dedup suppressed trace_id=${flow.root.trace.value} key=${repeat.cacheKey}")
    }

    /**
     * A countdown briefing still speaks, but it leaves a destination card on screen: covering it would take away the
     * related-question buttons the passenger may be about to press (T-076 live).
     */
    private fun showAutomatic(card: CardState) = _state.update { if (countdownMayReplace(it.card)) it.copy(card = card) else it }

    /** Re-runs [request] past the dedup window: cache HIT replay and the forced-offline fallback probe. */
    private fun replay(title: String, request: BriefingRequest, target: BriefingPipeline) {
        val drive = _state.value.drive
        val flow = newFlow(drive?.sessionId ?: SessionId.mint(), drive?.route?.end ?: request.destination)
        scope.launch {
            runFlow(flow, profiles.selected.locale) {
                _state.update { it.copy(card = CardState.Loading(title)) }
                execute(flow, title, request, target, replay = true)
            }
        }
    }

    private suspend fun execute(flow: TraceFlow, title: String, request: BriefingRequest, target: BriefingPipeline, replay: Boolean) {
        lastRequest = request
        val traceId = flow.root.trace.value
        val started = System.currentTimeMillis()
        val outcome = target.run(request)
        val ended = System.currentTimeMillis()
        // shortcut: the pipeline runs cache and the model in one call, so only the model stage has a real duration; add per-stage timing in BriefingPipeline when one needs it.
        val briefing = outcome.briefing
        // A replay skips the dedup window; its trace keeps the passed check it always had.
        if (replay) flow.emit(TraceStage.DEDUP_CHECK, startMs = started, endMs = started, facts = TraceFacts.dedup(suppressed = false))
        flow.emit(TraceStage.CACHE_LOOKUP, startMs = started, endMs = started, facts = TraceFacts.cacheLookup(briefing.source == BriefingSource.CACHE))
        flow.emit(TraceStage.INFERENCE, startMs = started, endMs = ended, facts = TraceFacts.inference(briefing, outcome.latencyMs, if (FlavorConfig.TRACE_PAYLOAD) PromptBuilder().buildMasked(request) else null))
        flow.emit(TraceStage.SANITIZE, startMs = ended, endMs = ended, facts = TraceFacts.sanitize(briefing.text.value, AppLocale.KO))
        // The on-device model writes Korean; an en profile gets the ADR-036 translation, line by line, or Korean if it fails.
        val locale = profiles.selected.locale
        val english = if (locale == AppLocale.EN) localizer.toTwoLayer(RefinedTemplate(briefing.text.value, emptyList(), emptyList(), "", emptyList()), locale) else null
        english?.let { reportTranslations(flow, it.calls) }
        val utterances = english?.layer1?.map { it.value } ?: listOf(briefing.text.value)
        val voiceLocale = english?.locale ?: AppLocale.KO
        Log.i(TAG, MonitorLog.output(MonitorLog.Output.COUNTDOWN, locale, voiceLocale))
        // A replay is the passenger's own action and plays now; an arrival countdown cuts an automatic chain (ADR-065 supplement 1).
        val countdown = (request.trigger as? BriefingTrigger.ArrivalCountdown)?.minutesLeft?.takeUnless { replay }
        when {
            replay -> voice.start(utterances, voiceLocale, flow.tag())
            countdown != null -> if (!voice.startCountdown(countdown, utterances, voiceLocale, flow.tag())) {
                Log.i(TAG, "countdown dropped trace_id=$traceId countdown=$countdown")
                return
            }
            else -> voice.startWhenFree(utterances, voiceLocale, flow.tag())
        }
        Log.i(TAG, "briefing trace_id=$traceId source=${briefing.source} engine=${briefing.engineId} ms=${outcome.latencyMs} locale=${voiceLocale.tag}${countdown?.let { " countdown=$it" } ?: ""} text=${utterances.joinToString(" | ") { MonitorLog.raw(it) }}${english?.let { " ko=${MonitorLog.raw(briefing.text.value)}" } ?: ""}")
        val card = CardState.Shown(title, briefing, outcome.latencyMs, english?.layer2?.answerSummary ?: briefing.text.value)
        if (replay) _state.update { it.copy(card = card) } else showAutomatic(card)
        flow.delivered(MonitorLog.Output.COUNTDOWN, locale, voiceLocale)
    }

    private fun newFlow(session: SessionId, destination: String) = TraceFlow(SpanContext.root(session), destination, System::currentTimeMillis, ::emit)

    /** Runs the work of [flow]; one that ends without a delivery, cancelled by a newer request included, closes its root as skipped. */
    private suspend fun runFlow(flow: TraceFlow, profile: AppLocale, work: suspend () -> Unit) {
        try {
            work()
        } finally {
            flow.skipped(profile)
        }
    }

    /** One log line (counts and codes) and one span per translation pass. */
    private fun reportTranslations(flow: TraceFlow, calls: List<TranslationCall>) = calls.forEach {
        Log.i(TAG, MonitorLog.translate(it))
        flow.emit(TraceStage.TRANSLATION, startMs = it.startedAtMs, endMs = it.startedAtMs + it.latencyMs, facts = TraceFacts.translation(it))
    }

    /** Telemetry goes out on the IO scope and never holds a drive or an utterance. */
    private fun emit(span: Span) {
        scope.launch(Dispatchers.IO) { telemetry.send(span) }
    }

    /** The voice bar's chain ends and held briefings, as TTS spans under the briefing that made them. */
    fun onVoice(event: UtterancePlayer.Event) {
        TraceFacts.voiceSpan(event, System::currentTimeMillis)?.let(::emit)
    }

    private companion object {
        const val MAX_DELIVERED = 5
        const val MAX_SUGGESTIONS = 3
        const val TAG = "Gemma4AI"
        const val SIM_SECONDS_PER_TICK = 10
        const val TRAFFIC_DELAY_MIN = 5
        const val NO_EVIDENCE_EN = "I could not find related information"
    }
}

/**
 * Where a passenger's own question searches (T-112): the place index match of this trip, the same one prefetch used, so a
 * bank branch searches the bank category; the old POI table only when nothing matched. The trip's `match` goes with it once
 * the destination briefing has one ([inTrip], contract v2.6.0).
 */
internal fun followUpPoi(place: PlaceMatch?, mapped: PoiMatch?): PoiMatch? =
    place?.let { PoiMatch(it.entity ?: it.poiName, it.poiCategory, it.domainTag) } ?: mapped

/** A countdown briefing still speaks but never covers the related-question buttons of a destination card. */
internal fun countdownMayReplace(current: CardState?) = current !is CardState.Destination

/**
 * A slow central LLM can answer after a countdown briefing took the screen, so the destination card replaces automatic
 * cards; the passenger's own question, asked or answered, keeps the screen.
 */
internal fun destinationMayReplace(current: CardState?, questionPending: Boolean) = when (current) {
    null, is CardState.Shown -> true
    is CardState.Loading -> !questionPending
    else -> false
}
