package com.gemma4.ondevice

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

/** Keeps one pending request: a new launch or [cancel] drops the old one, so its late answer never reaches the screen. */
class LatestRequest(private val scope: CoroutineScope) {
    private var job: Job? = null

    val isActive: Boolean get() = job?.isActive == true

    fun launch(block: suspend () -> Unit) {
        job?.cancel()
        job = scope.launch { block() }
    }

    fun cancel() {
        job?.cancel()
        job = null
    }
}
