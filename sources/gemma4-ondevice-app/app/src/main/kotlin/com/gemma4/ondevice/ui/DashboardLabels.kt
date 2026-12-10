package com.gemma4.ondevice.ui

import com.gemma4.ondevice.ai.AppLocale

/**
 * Dashboard text in the profile language (T-152, T-112 live). Place names stay as typed: they are what TMAP searches.
 * The Dev QA panel stays Korean: it is a dev tool, hidden in prodFlip5, and the QA scripts press its buttons by label.
 */
data class DashboardLabels(
    val route: String, val from: String, val to: String, val profile: String, val profileNote: String, val start: String,
    val live: String, val idle: String, val timeLeft: String, val arrived: String, val distanceLeft: String, val delay: String,
    val delayMinutes: (Int) -> String, val endDrive: String, val tmapRoute: String, val schematicRoute: String,
) {
    fun remaining(minutes: Int, seconds: Int) = "%d:%02d".format(minutes, seconds)
}

fun dashboardLabels(locale: AppLocale): DashboardLabels = if (locale == AppLocale.EN) DASHBOARD_EN else DASHBOARD_KO

private val DASHBOARD_KO = DashboardLabels(
    route = "경로 설정", from = "출발지", to = "도착지", profile = "로컬 프로필  🔒 On-Device Only",
    profileNote = "프로필은 단말 밖으로 전송되지 않습니다. 서버에는 목적지 이름만 보냅니다.", start = "경로 탐색 & 주행 시작",
    live = "실시간 주행", idle = "경로를 탐색하면 주행 시뮬레이션이 시작됩니다.", timeLeft = "남은 시간", arrived = "도착",
    distanceLeft = "남은 거리", delay = "지연", delayMinutes = { "+${it}분" }, endDrive = "주행 종료", tmapRoute = "TMAP 실경로", schematicRoute = "개략 경로",
)

private val DASHBOARD_EN = DashboardLabels(
    route = "Route", from = "From", to = "To", profile = "Local profile  🔒 On-Device Only",
    profileNote = "Your profile never leaves this device. Only the destination name is sent to the server.", start = "Find route & start driving",
    live = "Live drive", idle = "Find a route to start the drive simulation.", timeLeft = "Time left", arrived = "Arrived",
    distanceLeft = "Distance left", delay = "Delay", delayMinutes = { "+$it min" }, endDrive = "End drive", tmapRoute = "TMAP route", schematicRoute = "Schematic route",
)
