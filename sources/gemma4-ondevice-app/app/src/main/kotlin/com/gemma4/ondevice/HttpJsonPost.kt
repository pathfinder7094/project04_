package com.gemma4.ondevice

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import com.gemma4.ondevice.rag.IndexReply
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

/**
 * The single network adapter shared by the core modules. Throws on transport errors and non-2xx.
 * Cancelling the caller (a client deadline) closes the connection, because a blocked socket read ignores coroutine cancellation.
 */
suspend fun httpPostJson(
    url: String,
    jsonBody: String,
    readTimeoutMs: Int,
    headers: Map<String, String> = emptyMap(),
): String = coroutineScope {
    val connection = URL(url).openConnection() as HttpURLConnection
    val call = async(Dispatchers.IO) {
        try {
            connection.requestMethod = "POST"
            connection.connectTimeout = 3_000
            connection.readTimeout = readTimeoutMs
            connection.doOutput = true
            connection.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            headers.forEach { (name, value) -> connection.setRequestProperty(name, value) }
            connection.outputStream.use { it.write(jsonBody.toByteArray()) }
            val code = connection.responseCode
            if (code !in 200..299) throw IOException("HTTP $code from $url")
            connection.inputStream.bufferedReader().use { it.readText() }
        } catch (e: IOException) {
            ensureActive() // the socket error came from our own disconnect: report the cancellation, not the close
            throw e
        } finally {
            connection.disconnect()
        }
    }
    try {
        call.await()
    } catch (e: CancellationException) {
        connection.disconnect()
        throw e
    }
}

/** GET for static content: returns status, ETag and body, so 304 Not Modified is a reply, not an error. Throws on transport errors. */
suspend fun httpGet(url: String, headers: Map<String, String>, readTimeoutMs: Int = 5_000): IndexReply = withContext(Dispatchers.IO) {
    val connection = URL(url).openConnection() as HttpURLConnection
    try {
        connection.connectTimeout = 3_000
        connection.readTimeout = readTimeoutMs
        headers.forEach { (name, value) -> connection.setRequestProperty(name, value) }
        val code = connection.responseCode
        val body = if (code == 200) connection.inputStream.bufferedReader().use { it.readText() } else ""
        IndexReply(code, connection.getHeaderField("ETag"), body)
    } finally {
        connection.disconnect()
    }
}
