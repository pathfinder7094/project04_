package com.gemma4.ondevice

import android.content.Context
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import com.gemma4.ondevice.ai.AppLocale
import java.util.Locale

/** Android TTS behind [UtterancePlayer]; [onDone] reports each finished utterance id from the TTS thread. */
class TtsSpeaker(context: Context) : UtterancePlayer.Engine {
    @Volatile
    var onDone: (String) -> Unit = {}

    @Volatile
    private var ready = false
    private val tts: TextToSpeech = TextToSpeech(context.applicationContext) { status ->
        if (status == TextToSpeech.SUCCESS) {
            ready = true
            Log.i(TAG, "TTS ready ko-KR=${tts.isLanguageAvailable(Locale.KOREA)} en-US=${tts.isLanguageAvailable(Locale.US)}")
        } else {
            Log.w(TAG, "TTS init failed status=$status")
        }
    }

    init {
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String) { Log.i(TAG, "tts start $utteranceId") }
            override fun onDone(utteranceId: String) { Log.i(TAG, "tts done $utteranceId"); onDone.invoke(utteranceId) }
            override fun onStop(utteranceId: String, interrupted: Boolean) { Log.i(TAG, "tts stop $utteranceId interrupted=$interrupted") }
            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String) { Log.w(TAG, "tts error $utteranceId"); onDone.invoke(utteranceId) }
        })
    }

    /** Speaks in [locale]. Returns false when that voice is not installed; the card still shows the text. */
    override fun speak(text: String, locale: AppLocale, flush: Boolean, id: String): Boolean {
        if (!ready) return false
        val result = tts.setLanguage(if (locale == AppLocale.EN) Locale.US else Locale.KOREA)
        if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
            Log.w(TAG, "TTS voice missing for ${locale.tag} (setLanguage=$result)")
            return false
        }
        return tts.speak(text, if (flush) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD, null, id) == TextToSpeech.SUCCESS
    }

    override fun stop() {
        tts.stop()
    }

    private companion object {
        const val TAG = "Gemma4AI"
    }
}
