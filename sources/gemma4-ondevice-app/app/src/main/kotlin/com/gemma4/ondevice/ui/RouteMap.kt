package com.gemma4.ondevice.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.PathMeasure
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.gemma4.ondevice.GeoPoint
import kotlin.math.cos
import kotlin.math.min

private val MapBg = Color(0xFF0E1B33)
private val Street = Color(0xFF1B2C4D)
private val River = Color(0xFF123358)
private val RouteSky = Color(0xFF4FC3F7)
private val Traveled = Color(0xFF64FFDA)
private val EndPin = Color(0xFFFFC857)
private val Jam = Color(0xFFFF5370)

/**
 * Route map drawn on a Canvas with no tiles or API key. With a TMAP polyline in [path] (2+ points)
 * it draws the real road shape; otherwise it falls back to a schematic curve seeded by the place names.
 */
@Composable
fun RouteMap(start: String, end: String, path: List<GeoPoint>, progress: Float, delayed: Boolean, routeLabel: (real: Boolean) -> String, modifier: Modifier = Modifier) {
    val textMeasurer = rememberTextMeasurer()
    val seed = "$start→$end".hashCode()
    Canvas(modifier.fillMaxWidth().height(210.dp).clip(RoundedCornerShape(12.dp)).background(MapBg)) {
        val real = path.size >= 2
        drawStreets(seed, river = !real)
        val route = if (real) polyline(projectToCanvas(path, size.width, size.height, 24.dp.toPx())) else routePath(seed, size)
        val measure = PathMeasure().apply { setPath(route, false) }
        val length = measure.length
        val carAt = length * progress.coerceIn(0f, 1f)
        val line = 6.dp.toPx()

        drawPath(segment(measure, 0f, length), RouteSky.copy(alpha = 0.55f), style = Stroke(line, cap = StrokeCap.Round, pathEffect = PathEffect.dashPathEffect(floatArrayOf(18f, 12f))))
        if (delayed) drawPath(segment(measure, carAt, (carAt + length * 0.15f).coerceAtMost(length)), Jam, style = Stroke(line * 1.2f, cap = StrokeCap.Round))
        drawPath(segment(measure, 0f, carAt), Traveled, style = Stroke(line * 1.2f, cap = StrokeCap.Round))

        val startPt = measure.getPosition(0f)
        val endPt = measure.getPosition(length)
        drawPin(startPt, Traveled)
        drawPin(endPt, EndPin)
        val car = measure.getPosition(carAt)
        drawCircle(Color.White, 10.dp.toPx(), car)
        drawCircle(RouteSky, 6.dp.toPx(), car)

        drawLabel(textMeasurer, start, startPt, above = false)
        drawLabel(textMeasurer, end, endPt, above = false)
        drawText(
            textMeasurer.measure(routeLabel(real), TextStyle(color = RouteSky, fontSize = 10.sp)),
            topLeft = Offset(8.dp.toPx(), 6.dp.toPx()),
        )
    }
}

private fun unit(seed: Int, shift: Int) = ((seed ushr shift) and 0xFF) / 255f

/** Start bottom-left, destination top-right, with a seed-dependent bend so each route looks distinct. */
private fun routePath(seed: Int, size: Size): Path = Path().apply {
    val (w, h) = size
    moveTo(w * 0.12f, h * 0.82f)
    cubicTo(
        w * (0.25f + unit(seed, 0) * 0.35f), h * (0.25f + unit(seed, 8) * 0.4f),
        w * (0.45f + unit(seed, 16) * 0.35f), h * (0.55f + unit(seed, 24) * 0.35f),
        w * 0.86f, h * 0.2f,
    )
}

/**
 * Projects lat/lng onto a [width] x [height] canvas: north up, longitude scaled by cos(mean latitude)
 * so the road keeps its shape, uniform scale to fit inside [padding], centered on both axes.
 */
internal fun projectToCanvas(points: List<GeoPoint>, width: Float, height: Float, padding: Float): List<Offset> {
    val meanLat = points.sumOf { it.lat } / points.size
    val lngScale = cos(Math.toRadians(meanLat))
    val xs = points.map { it.lng * lngScale }
    val ys = points.map { -it.lat }
    val (minX, maxX) = xs.min() to xs.max()
    val (minY, maxY) = ys.min() to ys.max()
    val availW = width - 2 * padding
    val availH = height - 2 * padding
    val sx = if (maxX > minX) availW / (maxX - minX) else Double.POSITIVE_INFINITY
    val sy = if (maxY > minY) availH / (maxY - minY) else Double.POSITIVE_INFINITY
    val scale = min(sx, sy).takeIf { it.isFinite() } ?: 0.0
    val offsetX = padding + (availW - (maxX - minX) * scale) / 2
    val offsetY = padding + (availH - (maxY - minY) * scale) / 2
    return xs.indices.map { i -> Offset((offsetX + (xs[i] - minX) * scale).toFloat(), (offsetY + (ys[i] - minY) * scale).toFloat()) }
}

private fun polyline(points: List<Offset>): Path = Path().apply {
    moveTo(points.first().x, points.first().y)
    points.drop(1).forEach { lineTo(it.x, it.y) }
}

private fun segment(measure: PathMeasure, from: Float, to: Float): Path = Path().also { measure.getSegment(from, to, it, true) }

private fun DrawScope.drawStreets(seed: Int, river: Boolean) {
    val step = 28.dp.toPx()
    var x = 0f
    while (x < size.width) { drawLine(Street, Offset(x, 0f), Offset(x, size.height), 1f); x += step }
    var y = 0f
    while (y < size.height) { drawLine(Street, Offset(0f, y), Offset(size.width, y), 1f); y += step }
    if (!river) return
    val band = Path().apply {
        val mid = size.height * (0.45f + unit(seed, 4) * 0.15f)
        moveTo(0f, mid)
        cubicTo(size.width * 0.3f, mid - 40f, size.width * 0.6f, mid + 50f, size.width, mid - 10f)
    }
    drawPath(band, River, style = Stroke(22.dp.toPx(), cap = StrokeCap.Butt))
}

private fun DrawScope.drawPin(at: Offset, color: Color) {
    drawCircle(color, 8.dp.toPx(), at)
    drawCircle(MapBg, 3.5.dp.toPx(), at)
}

private fun DrawScope.drawLabel(measurer: TextMeasurer, text: String, at: Offset, above: Boolean) {
    val layout = measurer.measure(text, TextStyle(color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.SemiBold))
    val pad = 4.dp.toPx()
    val x = (at.x - layout.size.width / 2f).coerceIn(pad, size.width - layout.size.width - pad)
    val y = if (above) at.y - 14.dp.toPx() - layout.size.height else at.y + 12.dp.toPx()
    drawRoundRect(MapBg.copy(alpha = 0.85f), Offset(x - pad, y - pad / 2), Size(layout.size.width + pad * 2, layout.size.height + pad), CornerRadius(pad))
    drawText(layout, topLeft = Offset(x, y))
}
