package com.dms.edge

import android.content.Context
import android.net.wifi.WifiManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.dms.edge.audio.VietnameseVoiceAlert
import com.dms.edge.model.DmsTelemetryState
import com.dms.edge.model.EventClip
import com.dms.edge.network.EdgeApiClient
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    private lateinit var voiceAlert: VietnameseVoiceAlert
    private var wifiLock: WifiManager.WifiLock? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        voiceAlert = VietnameseVoiceAlert(this)

        // Giữ kết nối Wi-Fi Direct / LAN ổn định khi chạy nền trên xe (Zero-SIM Mode A)
        val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
        wifiLock = wm?.createWifiLock(WifiManager.WIFI_MODE_FULL_LOW_LATENCY, "dms:edge_lock")
        wifiLock?.acquire()

        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                DmsCompanionScreen(voiceAlert = voiceAlert)
            }
        }
    }

    override fun onDestroy() {
        if (wifiLock?.isHeld == true) wifiLock?.release()
        voiceAlert.release()
        super.onDestroy()
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DmsCompanionScreen(voiceAlert: VietnameseVoiceAlert) {
    val scope = rememberCoroutineScope()
    var edgeHost by remember { mutableStateOf("192.168.4.1") }
    var edgePort by remember { mutableStateOf("8080") }
    var apiToken by remember { mutableStateOf("") }
    var voiceEnabled by remember { mutableStateOf(true) }
    var activeTab by remember { mutableIntStateOf(0) }
    var state by remember { mutableStateOf(DmsTelemetryState()) }
    var events by remember { mutableStateOf<List<EventClip>>(emptyList()) }
    var statusMsg by remember { mutableStateOf("Sẵn sàng kết nối hộp Edge") }

    val baseUrl = remember(edgeHost, edgePort) { "http://${edgeHost.trim()}:${edgePort.trim()}" }
    val client = remember(baseUrl, apiToken) { EdgeApiClient(baseUrl, apiToken) }

    LaunchedEffect(client, voiceEnabled) {
        while (true) {
            client.fetchState().onSuccess { st ->
                state = st
                statusMsg = "Đã kết nối • ${st.fps} FPS (${st.latencyMs} ms)"
                if (voiceEnabled && st.level != "NORMAL") {
                    voiceAlert.speakForState(st.level, st.reason)
                }
            }.onFailure { err ->
                statusMsg = "Mất kết nối Edge: ${err.message}"
            }
            delay(500L)
        }
    }

    val bannerColor = when (state.level) {
        "ALERT_LEVEL_2_CRITICAL" -> Color(0xFFB91C1C)
        "ALERT_LEVEL_1_WARNING" -> Color(0xFFB45309)
        else -> Color(0xFF047857)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("DMS Edge Companion (Zero-SIM)", fontWeight = FontWeight.Bold) }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .padding(padding)
                .fillMaxSize()
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Card(colors = CardDefaults.cardColors(containerColor = bannerColor)) {
                Column(modifier = Modifier.fillMaxWidth().padding(14.dp)) {
                    Text(state.level, fontWeight = FontWeight.Bold, fontSize = 18.sp, color = Color.White)
                    Text(state.reason.ifBlank { "Lái xe bình thường" }, color = Color.White)
                    Text(statusMsg, fontSize = 12.sp, color = Color.White.copy(alpha = 0.85f))
                }
            }

            TabRow(selectedTabIndex = activeTab) {
                Tab(selected = activeTab == 0, onClick = { activeTab = 0 }, text = { Text("Giám sát") })
                Tab(selected = activeTab == 1, onClick = { activeTab = 1 }, text = { Text("Điểm an toàn") })
                Tab(
                    selected = activeTab == 2,
                    onClick = {
                        activeTab = 2
                        scope.launch { client.fetchEvents().onSuccess { events = it } }
                    },
                    text = { Text("Sự kiện") }
                )
            }

            when (activeTab) {
                0 -> {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedTextField(
                            value = edgeHost,
                            onValueChange = { edgeHost = it },
                            label = { Text("IP hộp Edge") },
                            modifier = Modifier.weight(2f)
                        )
                        OutlinedTextField(
                            value = edgePort,
                            onValueChange = { edgePort = it },
                            label = { Text("Cổng") },
                            modifier = Modifier.weight(1f)
                        )
                    }
                    OutlinedTextField(
                        value = apiToken,
                        onValueChange = { apiToken = it },
                        label = { Text("Bearer Token (tùy chọn)") },
                        modifier = Modifier.fillMaxWidth()
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = { scope.launch { client.sendControl("calibrate") } }) {
                            Text("Hiệu chuẩn góc đầu")
                        }
                        OutlinedButton(onClick = { voiceEnabled = !voiceEnabled }) {
                            Text(if (voiceEnabled) "Giọng nói VN: BẬT" else "Giọng nói VN: TẮT")
                        }
                    }
                    Text("PERCLOS: ${(state.perclos * 100).toInt()}%  |  Nhắm mắt: ${state.consecClosedSec}s")
                    Text("Hướng mắt (Gaze): ${state.gaze.direction} (x=${state.gaze.gazeX}, y=${state.gaze.gazeY})")
                    Text("Tài xế (Face ID): ${state.driver.name} (${(state.driver.similarity * 100).toInt()}%)")
                    if (state.webrtcUrl.isNotBlank()) {
                        Text("Luồng WebRTC: ${state.webrtcUrl}", fontSize = 12.sp, color = Color(0xFF93C5FD))
                    }
                }
                1 -> {
                    Card(modifier = Modifier.fillMaxWidth()) {
                        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            Text(
                                "Điểm lái xe an toàn: ${state.safetyScore.score}/100 (Hạng ${state.safetyScore.grade})",
                                fontSize = 20.sp,
                                fontWeight = FontWeight.Bold
                            )
                            Text("Cảnh báo sớm: ${state.safetyScore.warningCount} • Khẩn cấp: ${state.safetyScore.criticalCount}")
                            Text("Che camera: ${state.safetyScore.occlusionCount} • Liếc mắt: ${state.safetyScore.gazeAwayCount}")
                            Button(
                                onClick = {
                                    scope.launch {
                                        client.enrollDriver("driver_01", "Tài xế chính").onSuccess { statusMsg = it }
                                    }
                                }
                            ) {
                                Text("Đăng ký khuôn mặt tài xế hiện tại (Face ID)")
                            }
                        }
                    }
                }
                2 -> {
                    LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        items(events) { ev ->
                            Card(modifier = Modifier.fillMaxWidth()) {
                                Column(modifier = Modifier.padding(12.dp)) {
                                    Text("${ev.time} • ${ev.level}", fontWeight = FontWeight.Bold)
                                    Text(ev.reason)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
