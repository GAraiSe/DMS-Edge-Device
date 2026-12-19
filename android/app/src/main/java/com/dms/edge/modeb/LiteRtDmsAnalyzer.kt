package com.dms.edge.modeb

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import com.google.ai.edge.litert.CompiledModel
import java.io.File

/**
 * Mode B (Standalone Android Head Unit — DMS-11):
 * Chạy trực tiếp `dms_multitask_static.tflite` bằng Google LiteRT trên màn hình Android ô tô
 * (UIS7862 / Snapdragon 665-685) mà không cần mua hộp AI rời, kèm điều tiết FPS theo nhiệt độ.
 */
class LiteRtDmsAnalyzer(private val context: Context) {
    private var model: CompiledModel? = null
    var targetFps: Int = 15
        private set

    fun loadModelFromAssets(assetFileName: String = "dms_multitask_static.tflite"): Boolean {
        return runCatching {
            val outFile = File(context.filesDir, assetFileName)
            if (!outFile.exists()) {
                context.assets.open(assetFileName).use { input ->
                    outFile.outputStream().use { output -> input.copyTo(output) }
                }
            }
            model = CompiledModel.create(outFile.absolutePath)
            true
        }.getOrDefault(false)
    }

    /**
     * Tự động hạ nhịp suy luận 15 FPS -> 10 FPS khi thiết bị nóng (>42°C) để tránh thermal throttling.
     */
    fun updateThermalBudget(): Int {
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tempTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 300) ?: 300
        val tempC = tempTenths / 10f
        targetFps = when {
            tempC >= 46f -> 8
            tempC >= 42f -> 10
            else -> 15
        }
        return targetFps
    }

    fun close() {
        model?.close()
        model = null
    }
}
