package com.dms.edge.model

data class GazeState(
    val gazeX: Float = 0f,
    val gazeY: Float = 0f,
    val lookingAway: Boolean = false,
    val direction: String = "CENTER"
)

data class DriverIdentity(
    val driverId: String = "unknown",
    val name: String = "Chưa đăng ký tài xế",
    val similarity: Float = 0f,
    val verified: Boolean = false
)

data class SafetyScoreState(
    val score: Int = 100,
    val grade: String = "A",
    val tripDurationSec: Float = 0f,
    val warningCount: Int = 0,
    val criticalCount: Int = 0,
    val occlusionCount: Int = 0,
    val gazeAwayCount: Int = 0
)

data class DmsTelemetryState(
    val level: String = "NORMAL",
    val reason: String = "Đang kết nối hộp Edge...",
    val fps: Float = 0f,
    val latencyMs: Float = 0f,
    val perclos: Float = 0f,
    val consecClosedSec: Float = 0f,
    val noFaceSec: Float = 0f,
    val yaw: Float = 0f,
    val pitch: Float = 0f,
    val faceDetected: Boolean = false,
    val webrtcUrl: String = "",
    val gaze: GazeState = GazeState(),
    val driver: DriverIdentity = DriverIdentity(),
    val safetyScore: SafetyScoreState = SafetyScoreState()
)

data class EventClip(
    val id: String,
    val time: String,
    val level: String,
    val reason: String,
    val videoUrl: String?,
    val imageUrl: String?
)
