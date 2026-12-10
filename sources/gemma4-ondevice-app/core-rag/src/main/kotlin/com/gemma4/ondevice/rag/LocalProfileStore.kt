package com.gemma4.ondevice.rag

import com.gemma4.ondevice.ai.AppLocale

/** A driving profile kept on the device. It shapes local prompts and is never serialized for the network. */
data class LocalProfile(
    val id: String,
    val label: String,
    val drivesEv: Boolean,
    val locale: AppLocale = AppLocale.KO,
    val residency: String? = null,
)

class LocalProfileStore(
    val profiles: List<LocalProfile> = DEFAULTS,
) {
    @Volatile
    var selected: LocalProfile = profiles.first()
        private set

    fun select(id: String) {
        selected = profiles.first { it.id == id }
    }

    companion object {
        val DEFAULTS = listOf(
            LocalProfile("commuter", "출퇴근 기본", drivesEv = false),
            LocalProfile("ev", "EV 차주", drivesEv = true),
            LocalProfile("visitor", "첫 방문객", drivesEv = false),
            LocalProfile("foreign_resident", "Foreign resident", drivesEv = false, locale = AppLocale.EN, residency = "E-7"),
        )
    }
}
