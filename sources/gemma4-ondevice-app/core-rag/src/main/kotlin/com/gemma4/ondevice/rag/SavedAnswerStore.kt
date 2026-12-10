package com.gemma4.ondevice.rag

import com.gemma4.ondevice.ai.AppLocale
import com.gemma4.ondevice.ai.RefinedTemplate
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.json.Json
import java.io.File

/** One delivered answer as the screen showed it: the question, the localized template with its sources and excerpts, and where it came from. */
@Serializable
data class SavedAnswer(
    val id: String,
    val question: String,
    val template: RefinedTemplate,
    @SerialName("voice_locale") val voiceLocale: AppLocale,
    @SerialName("source_label") val sourceLabel: String,
    @SerialName("trace_id") val traceId: String,
    @SerialName("answered_at_ms") val answeredAtMs: Long,
    @SerialName("model_version") val modelVersion: String? = null,
    @SerialName("corpus_version") val corpusVersion: String? = null,
    /** The summary named the destination (ADR-045 ⑥): no answer lines are left, only the quote and the sources. */
    @SerialName("evidence_only") val evidenceOnly: Boolean = false,
)

/**
 * `saved_answers`: answers kept on this device only, newest first, in one app-private file. It holds no profile
 * data and has no way to send anything; it is separate from [LocalProfileStore].
 */
class SavedAnswerStore(private val file: File) {
    @Synchronized
    fun all(): List<SavedAnswer> = runCatching { json.decodeFromString(serializer, file.readText()) }.getOrDefault(emptyList())

    /** Saving an answer that is already kept replaces it in place, so a double tap keeps one copy. */
    @Synchronized
    fun save(answer: SavedAnswer): List<SavedAnswer> {
        val kept = all()
        return write(if (kept.any { it.id == answer.id }) kept.map { if (it.id == answer.id) answer else it } else listOf(answer) + kept)
    }

    @Synchronized
    fun delete(id: String): List<SavedAnswer> = write(all().filterNot { it.id == id })

    /** Writes a sibling file and renames it over the old one, so a crash mid-write never loses the archive. */
    private fun write(answers: List<SavedAnswer>): List<SavedAnswer> {
        val tmp = File(file.path + ".tmp")
        tmp.writeText(json.encodeToString(serializer, answers))
        check(tmp.renameTo(file)) { "could not replace ${file.name}" }
        return answers
    }

    private companion object {
        val json = Json { ignoreUnknownKeys = true }
        val serializer = ListSerializer(SavedAnswer.serializer())
    }
}
