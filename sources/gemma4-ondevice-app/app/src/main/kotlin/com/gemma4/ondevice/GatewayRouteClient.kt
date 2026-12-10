package com.gemma4.ondevice

import com.gemma4.ondevice.rag.PoiInfo
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.coroutines.withTimeoutOrNull

@Serializable
data class RouteRequestBody(
    @SerialName("start_name") val startName: String,
    @SerialName("end_name") val endName: String,
    @SerialName("session_id") val sessionId: String? = null,
)

@Serializable
private data class RouteResponseBody(
    val totalTime: Int = 0,
    val totalDistance: Int = 0,
    val coordinates: List<List<Double>> = emptyList(),
    @SerialName("end_poi") val endPoi: PoiInfo? = null,
)

/** Gateway sends `[lat, lng]` pairs (already flipped from TMAP's `[lng, lat]`); drops pairs that are not valid coordinates. */
internal fun parseCoordinates(raw: List<List<Double>>): List<GeoPoint> = raw.mapNotNull { pair ->
    val lat = pair.getOrNull(0) ?: return@mapNotNull null
    val lng = pair.getOrNull(1) ?: return@mapNotNull null
    if (lat in -90.0..90.0 && lng in -180.0..180.0) GeoPoint(lat, lng) else null
}

/**
 * Calls gateway `POST /api/v1/route` with the caller's trace [headers] (`traceparent`, `X-Trace-Id`, `X-Session-Id`).
 * Returns null on transport/server failure so local simulation continues uninterrupted.
 */
class GatewayRouteClient(
    private val baseUrl: String,
    private val post: suspend (url: String, jsonBody: String, headers: Map<String, String>) -> String,
) {
    suspend fun fetchRoute(start: String, end: String, headers: Map<String, String>): Route? = try {
        val body = json.encodeToString(RouteRequestBody.serializer(), RouteRequestBody(start, end, headers["X-Session-Id"]))
        val raw = withTimeoutOrNull(DEADLINE_MS) { post("$baseUrl/api/v1/route", body, headers) } ?: return null
        val parsed = json.decodeFromString(RouteResponseBody.serializer(), raw)
        if (parsed.totalTime > 0 && parsed.totalDistance > 0) {
            Route(start, end, parsed.totalDistance / 1000.0, parsed.totalTime, parseCoordinates(parsed.coordinates), parsed.endPoi)
        } else {
            null
        }
    } catch (e: Exception) {
        if (e is kotlinx.coroutines.CancellationException) throw e
        null
    }

    companion object {
        const val DEADLINE_MS = 8_000L
        private val json = Json { ignoreUnknownKeys = true }
    }
}
