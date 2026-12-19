plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.dms.edge"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.dms.edge"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0-cp3"
    }

    buildFeatures {
        compose = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.10.01")
    implementation(composeBom)
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")

    // Mode A (Zero-SIM Companion): kết nối hộp Edge Jetson/RK3576 qua Wi-Fi Direct / LAN
    implementation("com.squareup.okhttp3:okhttp:4.12.0")

    // Mode B (Android Head Unit Standalone): LiteRT + MediaPipe Face Landmarker
    implementation("com.google.ai.edge.litert:litert:1.0.1")
    implementation("com.google.mediapipe:tasks-vision:0.10.18")
}
