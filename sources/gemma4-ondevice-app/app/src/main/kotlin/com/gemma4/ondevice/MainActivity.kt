package com.gemma4.ondevice

import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.gemma4.ondevice.ai.AppLocale
import com.gemma4.ondevice.ui.DashboardScreen

/** Thin UI host: all state lives in [Gemma4Application], so fold/unfold only re-renders. */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Always-dark navy UI: force light status/nav icons regardless of the system theme.
        enableEdgeToEdge(SystemBarStyle.dark(Color.TRANSPARENT), SystemBarStyle.dark(Color.TRANSPARENT))
        val controller = (application as Gemma4Application).drive
        setContent { DashboardScreen(controller, showDevQaPanel = FlavorConfig.SHOW_DEV_QA_PANEL) }
    }

    /**
     * Dev QA: `adb input text` cannot type Korean, so `am start -f 0x20000000 --es dev_question|dev_destination …` takes the same path.
     * `--es dev_tts '<text>' [--es dev_tts_locale en]` speaks one human review item as written (T-139, human-review/README.md).
     */
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        if (!FlavorConfig.SHOW_DEV_QA_PANEL) return
        intent.getStringExtra("dev_question")?.let { (application as Gemma4Application).drive.ask(it) }
        intent.getStringExtra("dev_destination")?.let { (application as Gemma4Application).drive.startDrive("강남역", it) }
        intent.getStringExtra("dev_tts")?.let { text ->
            val locale = AppLocale.entries.firstOrNull { it.tag == intent.getStringExtra("dev_tts_locale") } ?: AppLocale.KO
            (application as Gemma4Application).drive.speakForReview(text, locale)
        }
    }
}
