package com.gemma4.ondevice.rag

import com.gemma4.ondevice.ai.Citation
import com.gemma4.ondevice.ai.DomainTag
import com.gemma4.ondevice.ai.RefinedTemplate
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** One H-T041 `offline_fallback_top50.json` entry: a pre-written spoken answer with its source. */
data class FallbackEntry(val docId: String, val domainTag: DomainTag, val titleOrFile: String, val ttsText: String, val citation: Citation) {
    /** Layer 1 speaks [ttsText]; Layer 2 shows it with its single citation. */
    fun toRefinedTemplate() = RefinedTemplate(ttsText, emptyList(), emptyList(), evidenceQuote = "", citations = listOf(citation))
}

/** Offline answers used first when the central server cannot answer (H-T041 schema `{version, entries[...]}`). */
class OfflineFallbackStore private constructor(private val entries: List<FallbackEntry>) {
    val size: Int get() = entries.size

    /**
     * The entry in [domainTag] (any domain when null) whose spoken text answers [query], or null so the passenger hears
     * that the server could not be reached (H-T152-QAFAIL A). The question words are its words of two or more letters
     * without the destination name ([poiName], also with a particle as in HMM의) and without question words ([STOP]).
     * At least two thirds of them must be in the entry's text (T-164); the destination named in the
     * title only breaks a tie. The title is left out of the overlap: every report title says 사업보고서.
     * shortcut: word overlap on 2-syllable Hangul stems, not retrieval; swap for on-device embeddings if top-50 grows.
     */
    fun lookup(domainTag: DomainTag?, poiName: String?, query: String): FallbackEntry? {
        val names = poiName?.let { WORD.findAll(it).map { m -> m.value.lowercase() }.toList() }.orEmpty()
        val words = WORD.findAll(query).map { it.value }
            .filter { w -> w.length >= 2 && names.none { it in w.lowercase() } && stem(w) !in STOP }.toList()
        if (words.isEmpty()) return null
        return entries.asSequence()
            .filter { domainTag == null || it.domainTag == domainTag }
            .map { e -> Triple(e, words.count { stem(it) in e.ttsText }, poiName != null && poiName in e.titleOrFile) }
            .filter { (_, hits) -> hits * 3 >= words.size * 2 }
            .maxWithOrNull(compareBy({ it.second }, { it.third }))?.first
    }

    @Serializable
    private data class StoreFile(val version: Int, val entries: List<Entry>)

    @Serializable
    private data class Entry(
        @SerialName("doc_id") val docId: String,
        @SerialName("domain_tag") val domainTag: String,
        @SerialName("title_or_file") val titleOrFile: String,
        @SerialName("tts_text") val ttsText: String,
        val citation: Citation,
    )

    companion object {
        /** Question words seen in real passenger and related questions (T-164); they say nothing about the topic. */
        private val STOP = setOf("무엇", "어떤", "어디", "언제", "누구", "경우", "있나", "하나", "필요", "주요", "해당", "가능", "어떻") +
            // Follow-up markers (RuleQueryRewriter FOLLOW_UP_MARKERS, T-168): they point back, the topic is in the other words.
            setOf("그럼", "그러", "거기", "그거", "그건", "그곳")
        private val WORD = Regex("""[\p{L}\p{N}]+""")

        /** Korean attaches particles and endings (계좌를, 개설하려면), so a Hangul word matches on its first two syllables. */
        private fun stem(word: String) = if (word.first() in '가'..'힣') word.take(2) else word
        private val json = Json { ignoreUnknownKeys = true }

        /** Entries outside the contract `domain_tag` enum or with no speech are dropped; an unreadable file gives an empty store. */
        fun parse(text: String): OfflineFallbackStore = try {
            OfflineFallbackStore(
                json.decodeFromString(StoreFile.serializer(), text).entries.mapNotNull { e ->
                    DomainTag.fromWire(e.domainTag)?.takeIf { e.ttsText.isNotBlank() }?.let { FallbackEntry(e.docId, it, e.titleOrFile, e.ttsText, e.citation) }
                },
            )
        } catch (e: IllegalArgumentException) {
            OfflineFallbackStore(emptyList())
        }
    }
}
