package com.gemma4.ondevice.ai

/** In-memory LRU of finished briefings keyed by [BriefingRequest.cacheKey]. */
class LocalBriefingCache(private val maxEntries: Int = 32) {
    private val entries = object : LinkedHashMap<String, Briefing>(16, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Briefing>) = size > maxEntries
    }

    @Synchronized
    fun get(key: String): Briefing? = entries[key]

    @Synchronized
    fun put(key: String, briefing: Briefing) {
        entries[key] = briefing
    }
}
