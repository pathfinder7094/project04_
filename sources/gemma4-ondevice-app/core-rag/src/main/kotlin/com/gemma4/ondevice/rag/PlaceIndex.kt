package com.gemma4.ondevice.rag

import com.gemma4.ondevice.ai.DomainTag
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.security.MessageDigest

/** `end_poi` of `/api/v1/route` (v2.2.0): the destination TMAP resolved, with its business category path. */
@Serializable
data class PoiInfo(
    val name: String,
    @SerialName("poi_id") val poiId: String? = null,
    @SerialName("biz_category") val bizCategory: List<String> = emptyList(),
)

/** A destination matched to the place-category index: [poiName] and [poiCategory] are what prefetch sends. */
data class PlaceMatch(val poiName: String, val poiCategory: String, val domainTag: DomainTag, val entity: String?)

/** `PlaceCategoryIndex` (contract v2.3.0, ADR-017): category and entity keywords built from the RAG corpus. */
class PlaceIndex private constructor(
    val version: Int,
    val corpusVersion: String,
    private val nameSuffixes: List<String>,
    private val categoryFirstSuffixes: List<String>,
    private val categories: List<Category>,
    private val entities: List<Entity>,
) {
    data class Category(val key: String, val label: String, val tmapTerms: List<String>, val domainTag: DomainTag)
    data class Entity(val name: String, val categoryKey: String, val domainTag: DomainTag, val docCount: Int)

    /**
     * Contract v2.3.0 rule, the same as the gateway's: the TMAP business category gives a candidate; the chosen name,
     * then TMAP's name, is checked for an entity on word boundaries after the suffixes come off; a stripped
     * `category_first_suffixes` word (지점) lets the candidate win. Null means no match, so the v2.1.0 briefing stays.
     */
    fun match(destination: String, endPoi: PoiInfo?): PlaceMatch? {
        val candidate = endPoi?.let { poi -> categories.firstOrNull { c -> c.tmapTerms.any { it in poi.bizCategory } } }
        for (name in listOfNotNull(destination.trim(), endPoi?.name?.trim()).filter(String::isNotEmpty).distinct()) {
            val (stripped, removed) = stripSuffixes(name)
            if (candidate != null && removed.any { it in categoryFirstSuffixes }) return PlaceMatch(name, candidate.key, candidate.domainTag, null)
            entities.filter { it.wordIn(stripped) }.maxWithOrNull(compareBy({ it.name.length }, { it.docCount }))
                ?.let { return PlaceMatch(name, it.categoryKey, it.domainTag, it.name) }
        }
        return candidate?.let { PlaceMatch(destination.trim(), it.key, it.domainTag, null) }
    }

    /** The index `label` of category [key], e.g. 은행 영업점 for bank_branch; null for a key the index does not have. */
    fun categoryLabel(key: String): String? = categories.firstOrNull { it.key == key }?.label

    /** The gateway's destination_words for each of [names]: the name without its suffixes, then its words; repeats dropped. */
    fun destinationWords(names: List<String>): List<String> =
        names.flatMap { name -> stripSuffixes(name.trim()).first.let { listOf(it) + it.split(Regex("""\s+""")) } }.filter(String::isNotBlank).distinct()

    /** Removes [nameSuffixes] from the end, longest first, until none is left; returns the rest and what came off. */
    private fun stripSuffixes(name: String): Pair<String, List<String>> {
        var rest = name
        val removed = mutableListOf<String>()
        while (true) {
            val cut = nameSuffixes.sortedByDescending { it.length }.firstOrNull { it.isNotEmpty() && rest.endsWith(it) && rest != it } ?: break
            rest = rest.removeSuffix(cut).trim()
            removed += cut
        }
        return rest to removed
    }

    /** '한국전력' is not in '한국전력기술': a letter or digit on either side breaks the match (H-T073). */
    private fun Entity.wordIn(text: String) = Regex("""(?<![\p{L}\p{N}])${Regex.escape(name)}(?![\p{L}\p{N}])""", RegexOption.IGNORE_CASE).containsMatchIn(text)

    @Serializable
    private data class Wire(
        val version: Int,
        @SerialName("corpus_version") val corpusVersion: String,
        @SerialName("name_suffixes") val nameSuffixes: List<String> = emptyList(),
        @SerialName("category_first_suffixes") val categoryFirstSuffixes: List<String> = emptyList(),
        val categories: List<WireCategory>,
        val entities: List<WireEntity>,
    )

    @Serializable
    private data class WireCategory(val key: String, val label: String, @SerialName("tmap_terms") val tmapTerms: List<String>, @SerialName("domain_tag") val domainTag: String)

    @Serializable
    private data class WireEntity(val name: String, @SerialName("category_key") val categoryKey: String, @SerialName("domain_tag") val domainTag: String, @SerialName("doc_count") val docCount: Int)

    companion object {
        private val json = Json { ignoreUnknownKeys = true }

        /** Null when [text] is not a place-category index; entries outside the contract enums are dropped. */
        fun parse(text: String): PlaceIndex? = runCatching { json.decodeFromString(Wire.serializer(), text) }.getOrNull()?.let { w ->
            PlaceIndex(
                w.version, w.corpusVersion, w.nameSuffixes, w.categoryFirstSuffixes,
                w.categories.mapNotNull { c -> DomainTag.fromWire(c.domainTag)?.let { Category(c.key, c.label, c.tmapTerms, it) } },
                w.entities.mapNotNull { e -> DomainTag.fromWire(e.domainTag)?.takeIf { e.name.isNotBlank() }?.let { Entity(e.name, e.categoryKey, it, e.docCount) } },
            )
        }
    }
}

/** A `GET /api/v1/place-index` reply: status, `ETag` header, body. */
data class IndexReply(val status: Int, val etag: String?, val body: String)

/**
 * Keeps the latest place-category index on the device (ADR-017): the bundled asset on first run, then whatever the
 * gateway sent last, written atomically. A failed or unverifiable refresh keeps the index already in use.
 */
class PlaceIndexCache(private val file: File, private val bundled: String) {
    fun current(): PlaceIndex = cached()?.let(PlaceIndex::parse) ?: checkNotNull(PlaceIndex.parse(bundled)) { "bundled place index is not valid" }

    /** Asks with `If-None-Match` only; 304 keeps the cache, 200 replaces it once the body's sha256 matches its ETag. */
    suspend fun refresh(baseUrl: String, get: suspend (url: String, headers: Map<String, String>) -> IndexReply): PlaceIndex {
        val inUse = cached() ?: bundled
        val reply = try {
            get("$baseUrl/api/v1/place-index", mapOf("If-None-Match" to etagOf(inUse)))
        } catch (e: Exception) {
            if (e is kotlinx.coroutines.CancellationException) throw e
            null
        }
        if (reply?.status == 200 && reply.etag == etagOf(reply.body) && PlaceIndex.parse(reply.body) != null) {
            val tmp = File(file.path + ".tmp")
            tmp.writeText(reply.body)
            check(tmp.renameTo(file)) { "could not replace ${file.name}" }
        }
        return current()
    }

    private fun cached(): String? = file.takeIf { it.isFile }?.readText()?.takeIf { PlaceIndex.parse(it) != null }

    private fun etagOf(body: String) = "\"" + MessageDigest.getInstance("SHA-256").digest(body.toByteArray()).joinToString("") { "%02x".format(it) } + "\""
}
