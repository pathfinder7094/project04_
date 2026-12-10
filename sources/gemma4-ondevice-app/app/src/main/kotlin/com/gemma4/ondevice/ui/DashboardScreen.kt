package com.gemma4.ondevice.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.gemma4.ondevice.FlavorConfig
import com.gemma4.ondevice.CardState
import com.gemma4.ondevice.rag.SavedAnswer
import com.gemma4.ondevice.DriveController
import com.gemma4.ondevice.DriveState
import com.gemma4.ondevice.UtterancePlayer
import com.gemma4.ondevice.ai.BriefingSource

private val Navy = Color(0xFF0A1428)
private val NavyCard = Color(0xFF13213D)
private val NavyLine = Color(0xFF26385E)
private val Sky = Color(0xFF4FC3F7)
private val Mint = Color(0xFF64FFDA)
private val Amber = Color(0xFFFFC857)
private val Muted = Color(0xFF9FB0CF)

private val START_PRESETS = listOf("강남역", "판교역", "서울역")
private val END_PRESETS = listOf("HMM 본사", "인천항", "부산신항")

@Composable
fun DashboardScreen(controller: DriveController, showDevQaPanel: Boolean) {
    val state by controller.state.collectAsStateWithLifecycle()
    val voice by controller.voiceState.collectAsStateWithLifecycle()
    val saved by controller.saved.collectAsStateWithLifecycle()
    val prefetched by controller.prefetchedAnswers.collectAsStateWithLifecycle()
    var evidenceOpen by rememberSaveable { mutableStateOf(false) }
    var archiveOpen by rememberSaveable { mutableStateOf(false) }
    var start by rememberSaveable { mutableStateOf(START_PRESETS.first()) }
    var end by rememberSaveable { mutableStateOf(END_PRESETS.first()) }

    MaterialTheme(colorScheme = darkColorScheme(primary = Sky, onPrimary = Navy, background = Navy, surface = NavyCard)) {
        Box(Modifier.fillMaxSize().background(Navy).safeDrawingPadding()) {
            Column(
                Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                val labels = dashboardLabels(state.profile.locale)
                Header(state.engineId, "${evidenceLabels(state.profile.locale).archive} ${saved.size}") { archiveOpen = true }
                Section(labels.route) {
                    PlaceField(labels.from, start, START_PRESETS) { start = it }
                    PlaceField(labels.to, end, END_PRESETS) { end = it }
                }
                Section(labels.profile) {
                    ChipRow(state.profiles.map { it.id to it.label }, state.profile.id, controller::selectProfile)
                    Text(labels.profileNote, color = Muted, fontSize = 12.sp)
                }
                Button(
                    onClick = { controller.startDrive(start, end) },
                    modifier = Modifier.fillMaxWidth().height(52.dp),
                    shape = RoundedCornerShape(12.dp),
                ) { Text(labels.start, fontWeight = FontWeight.Bold, fontSize = 16.sp) }
                DriveStatus(state.drive, start, end, labels, controller::stopDrive)
                if (showDevQaPanel) DevQaPanel(controller, enabled = state.drive != null)
                if (state.card != null) Spacer(Modifier.height(300.dp))
            }
            AnimatedVisibility(
                visible = state.card != null,
                modifier = Modifier.align(Alignment.BottomCenter).imePadding(),
                enter = slideInVertically { it } + fadeIn(),
                exit = slideOutVertically { it } + fadeOut(),
            ) {
                state.card?.let { card ->
                    val labels = evidenceLabels(state.profile.locale)
                    val back = state.destination?.takeIf { it !== card }?.let { labels.backToDestination }
                    BriefingOverlay(card, controller, voice, labels, saved = saved.any { it.id == card.answer()?.id }, prefetched.keys, back) { evidenceOpen = true }
                }
            }
            // A related answer the passenger picked opens straight into its evidence (ADR-018).
            LaunchedEffect(state.card) { if ((state.card as? CardState.ActionCard)?.openEvidence == true) evidenceOpen = true }
            val modalAnswer = state.card?.answer()
            if (evidenceOpen && modalAnswer != null) {
                EvidenceModal(
                    answer = modalAnswer,
                    labels = evidenceLabels(state.profile.locale),
                    voice = voice,
                    saved = saved.any { it.id == modalAnswer.id },
                    onSave = { controller.save(modalAnswer) },
                    onPlay = controller::playVoice,
                    onStop = controller::stopVoice,
                    onReplay = controller::speakAgain,
                    onDismiss = { evidenceOpen = false },
                )
            }
            if (archiveOpen) {
                SavedAnswersDialog(
                    answers = saved,
                    labels = evidenceLabels(state.profile.locale),
                    onOpen = { controller.reopen(it); archiveOpen = false; evidenceOpen = true },
                    onDelete = controller::deleteSaved,
                    onDismiss = { archiveOpen = false },
                )
            }
        }
    }
}

@Composable
private fun Header(engineId: String, archiveLabel: String, onArchive: () -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text("Gemma 4 Pre-Briefing", color = Color.White, fontSize = 24.sp, fontWeight = FontWeight.Bold)
            Text("$engineId · E2B INT4 · maxTokens ${FlavorConfig.MAX_TOKENS} · ${FlavorConfig.FLAVOR}", color = Sky, fontSize = 12.sp)
        }
        OutlinedButton(onClick = onArchive, border = BorderStroke(1.dp, Sky.copy(alpha = 0.6f))) { Text(archiveLabel, color = Sky) }
    }
}

@Composable
private fun Section(title: String, content: @Composable () -> Unit) {
    Surface(color = NavyCard, shape = RoundedCornerShape(16.dp), border = BorderStroke(1.dp, NavyLine)) {
        Column(Modifier.fillMaxWidth().padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(title, color = Color.White, fontWeight = FontWeight.SemiBold)
            content()
        }
    }
}

@Composable
private fun PlaceField(label: String, value: String, presets: List<String>, onChange: (String) -> Unit) {
    OutlinedTextField(
        value = value,
        onValueChange = onChange,
        label = { Text(label) },
        singleLine = true,
        modifier = Modifier.fillMaxWidth(),
        colors = OutlinedTextFieldDefaults.colors(focusedTextColor = Color.White, unfocusedTextColor = Color.White, unfocusedBorderColor = NavyLine),
    )
    ChipRow(presets.map { it to it }, value, onChange)
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ChipRow(options: List<Pair<String, String>>, selectedId: String, onSelect: (String) -> Unit) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        options.forEach { (id, label) ->
            FilterChip(
                selected = id == selectedId,
                onClick = { onSelect(id) },
                label = { Text(label) },
                colors = FilterChipDefaults.filterChipColors(labelColor = Muted, selectedContainerColor = Sky.copy(alpha = 0.2f), selectedLabelColor = Sky),
            )
        }
    }
}

@Composable
private fun DriveStatus(drive: DriveState?, start: String, end: String, labels: DashboardLabels, onStop: () -> Unit) {
    Section(labels.live) {
        RouteMap(
            start = drive?.route?.start ?: start,
            end = drive?.route?.end ?: end,
            path = drive?.route?.path.orEmpty(),
            progress = drive?.progress ?: 0f,
            delayed = (drive?.delaySec ?: 0) > 0,
            routeLabel = { real -> if (real) labels.tmapRoute else labels.schematicRoute },
        )
        if (drive == null) {
            Text(labels.idle, color = Muted)
            return@Section
        }
        Text("${drive.route.start} → ${drive.route.end}", color = Color.White)
        Text("Session: ${drive.sessionId.value}", color = Muted, fontSize = 11.sp)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Metric(labels.timeLeft, if (drive.arrived) labels.arrived else labels.remaining(drive.remainingSec / 60, drive.remainingSec % 60))
            Metric(labels.distanceLeft, "%.1f km".format(drive.remainingKm))
            Metric(labels.delay, labels.delayMinutes(drive.delaySec / 60))
        }
        LinearProgressIndicator(
            progress = { drive.progress },
            modifier = Modifier.fillMaxWidth().height(8.dp),
            color = Mint,
            trackColor = NavyLine,
        )
        if (drive.arrived) TextButton(onClick = onStop) { Text(labels.endDrive) }
    }
}

@Composable
private fun Metric(label: String, value: String) {
    Column {
        Text(label, color = Muted, fontSize = 12.sp)
        Text(value, color = Color.White, fontSize = 20.sp, fontWeight = FontWeight.Bold)
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun DevQaPanel(controller: DriveController, enabled: Boolean) {
    Surface(color = Color(0xFF1C1630), shape = RoundedCornerShape(16.dp), border = BorderStroke(1.dp, Amber.copy(alpha = 0.5f))) {
        Column(Modifier.fillMaxWidth().padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Dev QA Panel", color = Amber, fontWeight = FontWeight.SemiBold)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                listOf<Pair<String, () -> Unit>>(
                    "10분 전 점프" to { controller.jumpTo(10) },
                    "3분 전 점프" to { controller.jumpTo(3) },
                    "교통 정체" to controller::trafficJam,
                    "캐시 HIT" to controller::replayLast,
                    "폴백 테스트" to controller::fallbackTest,
                    "중앙 QA" to controller::askSampleQuestion,
                ).forEach { (label, action) ->
                    OutlinedButton(onClick = action, enabled = enabled, border = BorderStroke(1.dp, Amber.copy(alpha = if (enabled) 0.8f else 0.3f))) {
                        Text(label, color = if (enabled) Amber else Muted)
                    }
                }
            }
        }
    }
}

@Composable
private fun BriefingOverlay(card: CardState, controller: DriveController, voice: UtterancePlayer.State, labels: EvidenceLabels, saved: Boolean, ready: Set<String>, back: String?, onDetails: () -> Unit) {
    var question by rememberSaveable { mutableStateOf("") }
    Surface(
        // Layer 2 is long reading content, so the action card is opaque; short briefings stay translucent.
        color = if (card.answer() != null) Color(0xFF172A4F) else Color(0xE6172A4F),
        shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp),
        border = BorderStroke(1.dp, Sky.copy(alpha = 0.6f)),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("AI Pre-Briefing · ${card.title}", color = Sky, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                // T-096: from any later card, back to the destination's related questions; kept answers open at once.
                if (back != null) TextButton(onClick = controller::backToDestination) { Text(back, color = Mint) }
                TextButton(onClick = controller::dismissCard) { Text(labels.close, color = Muted) }
            }
            when (card) {
                is CardState.Loading -> Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp, color = Sky)
                    Text(card.message, color = Color.White)
                }
                is CardState.NoEvidence -> {
                    Text(labels.notFound, color = Amber, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                    Text(card.text, color = Color.White, fontSize = 19.sp, fontWeight = FontWeight.Medium, lineHeight = 27.sp)
                }
                is CardState.Review -> Text(card.text, color = Color.White, fontSize = 19.sp, fontWeight = FontWeight.Medium, lineHeight = 27.sp)
                is CardState.ActionCard -> ActionCardContent(card, saved, onDetails) { controller.save(card.answer) }
                is CardState.Destination -> DestinationContent(card, saved, ready, onDetails, { controller.save(card.answer) }, controller::selectSuggestion)
                is CardState.Shown -> {
                    Text(card.text, color = Color.White, fontSize = 19.sp, fontWeight = FontWeight.Medium, lineHeight = 27.sp)
                    Text("${labels.briefingSource(card.briefing.source)} · ${card.briefing.engineId} · ${card.latencyMs} ms", color = sourceColor(card.briefing.source), fontSize = 12.sp)
                }
            }
            if (card.answer() != null || card is CardState.Shown || card is CardState.NoEvidence || card is CardState.Review) {
                VoiceBar(voice, labels, controller::playVoice, controller::stopVoice, controller::speakAgain)
            }
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    value = question,
                    onValueChange = { question = it },
                    placeholder = { Text(labels.askHint) },
                    singleLine = true,
                    modifier = Modifier.weight(1f),
                    colors = OutlinedTextFieldDefaults.colors(focusedTextColor = Color.White, unfocusedTextColor = Color.White, unfocusedBorderColor = NavyLine),
                )
                Button(
                    onClick = { controller.ask(question); question = "" },
                    colors = ButtonDefaults.buttonColors(containerColor = Sky, contentColor = Navy),
                ) { Text(labels.ask) }
            }
        }
    }
}

private fun sourceColor(source: BriefingSource) = when (source) {
    BriefingSource.ON_DEVICE_LLM -> Mint
    BriefingSource.CACHE -> Sky
    BriefingSource.RULE_FALLBACK -> Amber
}

/** The saved-answer record behind a card that has sources, for the evidence modal and the archive. */
private fun CardState.answer(): SavedAnswer? = when (this) {
    is CardState.ActionCard -> answer
    is CardState.Destination -> answer
    else -> null
}
