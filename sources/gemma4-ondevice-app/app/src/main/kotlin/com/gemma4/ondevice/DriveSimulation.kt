package com.gemma4.ondevice

import com.gemma4.ondevice.rag.PoiInfo
import com.gemma4.ondevice.telemetry.SessionId
import kotlin.math.abs

data class GeoPoint(val lat: Double, val lng: Double)

/** [path] holds the TMAP road polyline when the gateway answered; empty means draw the schematic route. [endPoi] is the destination TMAP resolved (v2.2.0). */
data class Route(
    val start: String,
    val end: String,
    val distanceKm: Double,
    val durationSec: Int,
    val path: List<GeoPoint> = emptyList(),
    val endPoi: PoiInfo? = null,
)

/** One simulated drive. Countdown briefings fire once each when remaining time crosses them. */
data class DriveState(
    val route: Route,
    val sessionId: SessionId = SessionId.mint(),
    val elapsedSec: Int = 0,
    val delaySec: Int = 0,
    val firedCountdowns: Set<Int> = emptySet(),
) {
    val totalSec: Int get() = route.durationSec + delaySec
    val remainingSec: Int get() = (totalSec - elapsedSec).coerceAtLeast(0)
    val progress: Float get() = elapsedSec.coerceAtMost(totalSec).toFloat() / totalSec
    val remainingKm: Double get() = route.distanceKm * (1 - progress)
    val arrived: Boolean get() = remainingSec == 0
}

/** The newly crossed countdown (the smallest one, when a jump crosses several) and the state that records it. */
data class Step(val state: DriveState, val countdownMinutes: Int?)

object DriveSimulation {
    val COUNTDOWN_MINUTES = listOf(10, 3)

    /** Local fallback when the gateway route is unavailable: deterministic distance from the place names, no polyline. */
    fun planRoute(start: String, end: String): Route {
        val km = 8.0 + abs("$start→$end".hashCode() % 120) / 10.0
        return Route(start, end, km, (km * 140).toInt())
    }

    fun advance(state: DriveState, seconds: Int): Step = settle(state.copy(elapsedSec = state.elapsedSec + seconds))

    /** Dev QA: put the car [minutesLeft] from arrival and re-arm that countdown and the later ones. */
    fun jumpTo(state: DriveState, minutesLeft: Int): Step = settle(
        state.copy(
            elapsedSec = (state.totalSec - minutesLeft * 60).coerceAtLeast(0),
            firedCountdowns = state.firedCountdowns.filterTo(mutableSetOf()) { it > minutesLeft },
        ),
    )

    fun addDelay(state: DriveState, seconds: Int): DriveState = state.copy(delaySec = state.delaySec + seconds)

    /** Gateway route for drive [sessionId]: replaces only the route, and is ignored if that drive is no longer active. */
    fun applyRemoteRoute(state: DriveState?, sessionId: SessionId, route: Route): DriveState? =
        if (state?.sessionId == sessionId) state.copy(route = route) else state

    private fun settle(state: DriveState): Step {
        val crossed = COUNTDOWN_MINUTES.filter { state.remainingSec <= it * 60 && it !in state.firedCountdowns }
        return Step(state.copy(firedCountdowns = state.firedCountdowns + crossed), crossed.minOrNull())
    }
}
