package com.gemma4.ondevice.rag

import com.gemma4.ondevice.ai.DomainTag
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** A destination matched to an H-T041 `poi_domain_map.json` entry. Only [poiCategory] and [domainTag] leave the device. */
data class PoiMatch(val poiName: String, val poiCategory: String, val domainTag: DomainTag)

/** Local POI → `poi_category` / `domain_tag` table (H-T041 schema `{version, entries[{poi_name, poi_category, domain_tag}]}`). */
class PoiDomainMapper private constructor(private val entries: List<PoiMatch>) {
    val size: Int get() = entries.size

    /** The entry whose `poi_name` is the longest one contained in [destination], ignoring spaces and middle dots. */
    fun match(destination: String): PoiMatch? {
        val place = normalize(destination)
        return entries.filter { normalize(it.poiName) in place }.maxByOrNull { normalize(it.poiName).length }
    }

    @Serializable
    private data class MapFile(val version: Int, val entries: List<Entry>)

    @Serializable
    private data class Entry(
        @SerialName("poi_name") val poiName: String,
        @SerialName("poi_category") val poiCategory: String,
        @SerialName("domain_tag") val domainTag: String,
    )

    companion object {
        private val json = Json { ignoreUnknownKeys = true }

        private fun normalize(text: String) = text.filterNot { it.isWhitespace() || it == '·' }

        /** Entries outside the contract `domain_tag` enum are dropped; an unreadable file gives an empty mapper. */
        fun parse(text: String): PoiDomainMapper = try {
            PoiDomainMapper(
                json.decodeFromString(MapFile.serializer(), text).entries.mapNotNull { e ->
                    DomainTag.fromWire(e.domainTag)?.takeIf { normalize(e.poiName).isNotEmpty() }?.let { PoiMatch(e.poiName, e.poiCategory, it) }
                },
            )
        } catch (e: IllegalArgumentException) {
            PoiDomainMapper(emptyList())
        }
    }
}
