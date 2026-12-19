package com.dms.edge.audio

import android.content.Context
import android.speech.tts.TextToSpeech
import java.util.Locale

/**
 * Cảnh báo giọng nói tiếng Việt tự nhiên thay cho tiếng bíp đơn điệu (CP-3 / DMS-09).
 */
class VietnameseVoiceAlert(context: Context) : TextToSpeech.OnInitListener {
    private var tts: TextToSpeech? = TextToSpeech(context.applicationContext, this)
    private var ready = false
    private var lastSpokenMs = 0L

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val res = tts?.setLanguage(Locale("vi", "VN"))
            ready = res != TextToSpeech.LANG_MISSING_DATA && res != TextToSpeech.LANG_NOT_SUPPORTED
            tts?.setSpeechRate(1.05f)
        }
    }

    fun speakForState(level: String, reason: String, cooldownMs: Long = 4500L) {
        if (!ready || level == "NORMAL") return
        val now = System.currentTimeMillis()
        if (now - lastSpokenMs < cooldownMs) return
        lastSpokenMs = now

        val low = reason.lowercase(Locale.ROOT)
        val phrase = when {
            "che khuất" in low || "che khuat" in low ->
                "Cảnh báo! Camera đang bị che khuất, vui lòng kiểm tra ngay."
            "nhắm mắt" in low || "nham mat" in low || "perclos cao" in low ->
                "Nguy hiểm! Bạn đang buồn ngủ, hãy tập trung hoặc dừng xe nghỉ ngơi."
            "gục đầu" in low || "guc dau" in low ->
                "Cảnh báo khẩn cấp! Phát hiện gục đầu khi lái xe."
            "quay đầu" in low || "quay dau" in low ->
                "Chú ý! Vui lòng nhìn thẳng về phía trước."
            "ngáp" in low || "ngap" in low || "buồn ngủ" in low ->
                "Bạn có dấu hiệu mệt mỏi, hãy chú ý quan sát."
            else ->
                "Chú ý tập trung lái xe an toàn."
        }
        tts?.speak(phrase, TextToSpeech.QUEUE_FLUSH, null, "dms_alert_$now")
    }

    fun release() {
        tts?.stop()
        tts?.shutdown()
        tts = null
    }
}
