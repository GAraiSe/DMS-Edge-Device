package com.dms.edge.network

import com.dms.edge.model.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.util.concurrent.TimeUnit

/**
 * Mode A (Zero-SIM Companion): Giao tiếp với hộp Edge (Jetson / RK3576) qua LAN / Wi-Fi Direct
 * có hỗ trợ Bearer Token Auth (DMS-09 / DMS-10).
 */
class EdgeApiClient(
    private val baseUrl: String,
    private val apiToken: String = ""
) {
    private val client = OkHttpClient.Builder()
        .connectTimeout(2, TimeUnit.SECONDS)
        .readTimeout(3, TimeUnit.SECONDS)
        .build()

    private val jsonMediaType = "application/json; charset=utf-8".toMediaType()

    private fun Request.Builder.withAuth(): Request.Builder {
        if (apiToken.isNotBlank()) {
            header("Authorization", "Bearer $apiToken")
        }
        return this
    }

    suspend fun fetchState(): Result<DmsTelemetryState> = withContext(Dispatchers.IO) {
        runCatching {
            val req = Request.Builder()
                .url("${baseUrl.trimEnd('/')}/api/state")
                .withAuth()
                .get()
                .build()
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) error("HTTP ${resp.code}")
                val body = resp.body?.string() ?: error("Empty response")
                parseTelemetry(JSONObject(body))
            }
        }
    }

    suspend fun fetchEvents(): Result<List<EventClip>> = withContext(Dispatchers.IO) {
        runCatching {
            val req = Request.Builder()
                .url("${baseUrl.trimEnd('/')}/api/events")
                .withAuth()
                .get()
                .build()
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) error("HTTP ${resp.code}")
                val arr = JSONObject(resp.body?.string() ?: "{}").optJSONArray("events")
                val list = mutableListOf<EventClip>()
                if (arr != null) {
                    for (i in 0 until arr.length()) {
                        val o = arr.getJSONObject(i)
                        list.add(
                            EventClip(
                                id = o.optString("id"),
                                time = o.optString("time"),
                                level = o.optString("level"),
                                reason = o.optString("reason"),
                                videoUrl = o.optString("video_url").ifBlank { null },
                                imageUrl = o.optString("image_url").ifBlank { null }
                            )
                        )
                    }
                }
                list
            }
        }
    }

    suspend fun sendControl(action: String): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            val payload = JSONObject().put("action", action).toString()
            val req = Request.Builder()
                .url("${baseUrl.trimEnd('/')}/api/control")
                .withAuth()
                .post(payload.toRequestBody(jsonMediaType))
                .build()
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) error("HTTP ${resp.code}")
                JSONObject(resp.body?.string() ?: "{}").optString("message", "OK")
            }
        }
    }

    suspend fun enrollDriver(driverId: String, name: String): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            val payload = JSONObject()
                .put("driver_id", driverId)
                .put("name", name)
                .toString()
            val req = Request.Builder()
                .url("${baseUrl.trimEnd('/')}/api/driver/enroll")
                .withAuth()
                .post(payload.toRequestBody(jsonMediaType))
                .build()
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) error("HTTP ${resp.code}")
                JSONObject(resp.body?.string() ?: "{}").optString("message", "Đã đăng ký tài xế")
            }
        }
    }

    private fun parseTelemetry(o: JSONObject): DmsTelemetryState {
        val g = o.optJSONObject("gaze")
        val d = o.optJSONObject("driver")
        val s = o.optJSONObject("safety_score")
        return DmsTelemetryState(
            level = o.optString("level", "NORMAL"),
            reason = o.optString("reason", ""),
            fps = o.optDouble("fps", 0.0).toFloat(),
            latencyMs = o.optDouble("latency_ms", 0.0).toFloat(),
            perclos = o.optDouble("perclos", 0.0).toFloat(),
            consecClosedSec = o.optDouble("consec_closed_sec", 0.0).toFloat(),
            noFaceSec = o.optDouble("no_face_sec", 0.0).toFloat(),
            yaw = o.optDouble("yaw", 0.0).toFloat(),
            pitch = o.optDouble("pitch", 0.0).toFloat(),
            faceDetected = o.optBoolean("face_detected", false),
            webrtcUrl = o.optString("webrtc_url", ""),
            gaze = GazeState(
                gazeX = g?.optDouble("gaze_x", 0.0)?.toFloat() ?: 0f,
                gazeY = g?.optDouble("gaze_y", 0.0)?.toFloat() ?: 0f,
                lookingAway = g?.optBoolean("looking_away", false) ?: false,
                direction = g?.optString("direction", "CENTER") ?: "CENTER"
            ),
            driver = DriverIdentity(
                driverId = d?.optString("driver_id", "unknown") ?: "unknown",
                name = d?.optString("name", "Chưa đăng ký tài xế") ?: "Chưa đăng ký tài xế",
                similarity = d?.optDouble("similarity", 0.0)?.toFloat() ?: 0f,
                verified = d?.optBoolean("verified", false) ?: false
            ),
            safetyScore = SafetyScoreState(
                score = s?.optInt("score", 100) ?: 100,
                grade = s?.optString("grade", "A") ?: "A",
                tripDurationSec = s?.optDouble("trip_duration_sec", 0.0)?.toFloat() ?: 0f,
                warningCount = s?.optInt("warning_count", 0) ?: 0,
                criticalCount = s?.optInt("critical_count", 0) ?: 0,
                occlusionCount = s?.optInt("occlusion_count", 0) ?: 0,
                gazeAwayCount = s?.optInt("gaze_away_count", 0) ?: 0
            )
        )
    }
}
