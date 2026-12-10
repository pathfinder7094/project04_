package com.gemma4.ondevice.ui

import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.OutlinedButton
import androidx.compose.ui.Modifier
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import com.gemma4.ondevice.CardState
import com.gemma4.ondevice.ai.SuggestedQuestion
import com.gemma4.ondevice.ai.AppLocale

private val CardSky = Color(0xFF4FC3F7)
private val CardMint = Color(0xFF64FFDA)
private val CardMuted = Color(0xFF9FB0CF)

/** Layer 1 (the spoken answer) on the bottom card; Layer 2 opens in the evidence modal. */
@Composable
fun ActionCardContent(card: CardState.ActionCard, saved: Boolean, onDetails: () -> Unit, onSave: () -> Unit) {
    val labels = evidenceLabels(card.locale)
    val output = card.output
    Text("Layer 1 · ${if (card.locale == AppLocale.EN) "Voice answer" else "음성 답변"} (${output.locale.tag})", color = CardMuted, fontSize = 11.sp)
    Text(output.layer1.joinToString(" ") { it.value }, color = Color.White, fontSize = 19.sp, fontWeight = FontWeight.Medium, lineHeight = 27.sp)
    Text(card.answer.sourceLabel, color = CardSky, fontSize = 12.sp)
    Row(verticalAlignment = Alignment.CenterVertically) {
        TextButton(onClick = onDetails) { Text("${labels.details} · ${labels.sourceCount(output.layer2.citations.size)}", color = CardMint) }
        TextButton(onClick = onSave, enabled = !saved) { Text(if (saved) labels.saved else labels.save) }
    }
}

/** `destination_briefing` (ADR-018): the guidance sentences, their sources, and the related questions as buttons. */
@Composable
fun DestinationContent(card: CardState.Destination, saved: Boolean, ready: Set<String>, onDetails: () -> Unit, onSave: () -> Unit, onPick: (SuggestedQuestion) -> Unit) {
    val labels = evidenceLabels(card.locale)
    Text(card.body, color = Color.White, fontSize = 17.sp, fontWeight = FontWeight.Medium, lineHeight = 25.sp)
    Text(card.answer.sourceLabel, color = CardSky, fontSize = 12.sp)
    Row(verticalAlignment = Alignment.CenterVertically) {
        TextButton(onClick = onDetails) { Text("${labels.details} · ${labels.sourceCount(card.answer.template.citations.size)}", color = CardMint) }
        TextButton(onClick = onSave, enabled = !saved) { Text(if (saved) labels.saved else labels.save) }
    }
    if (card.questions.isNotEmpty()) Text(labels.related, color = CardSky, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
    card.questions.forEachIndexed { i, q ->
        OutlinedButton(onClick = { onPick(q) }, modifier = Modifier.fillMaxWidth()) {
            Text("${i + 1}. ${q.shown}", color = Color.White, modifier = Modifier.weight(1f))
            if (q.original in ready) Text(labels.ready, color = CardMint, fontSize = 11.sp)
        }
    }
}
