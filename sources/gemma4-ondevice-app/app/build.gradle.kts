plugins {
    id("com.android.application")
    kotlin("android")
    kotlin("plugin.compose")
    kotlin("plugin.serialization")
}

/** The environment variable, else the value in gradle.properties. */
fun setting(name: String): String = providers.environmentVariable(name).orElse(providers.gradleProperty(name)).get()

android {
    namespace = "com.gemma4.ondevice"
    compileSdk = 35
    buildToolsVersion = "35.0.0"

    defaultConfig {
        applicationId = "com.gemma4.ondevice"
        minSdk = 28
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
    }

    flavorDimensions += "target"
    productFlavors {
        create("devEmulator") {
            dimension = "target"
            applicationIdSuffix = ".dev"
            versionNameSuffix = "-dev"
            resValue("string", "api_base_url", setting("APP_GATEWAY_URL"))
            resValue("string", "ollama_url", setting("APP_OLLAMA_URL"))
        }
        create("prodFlip5") {
            dimension = "target"
            ndk { abiFilters += "arm64-v8a" }
            resValue("string", "api_base_url", setting("APP_PROD_GATEWAY_URL"))
            resValue("string", "ollama_url", "")
        }
    }

    // Other flavor constants live in src/<flavor>/kotlin/FlavorConfig.kt: BuildConfig would be generated Java.
    buildFeatures {
        compose = true
        buildConfig = false
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin { jvmToolchain(17) }

dependencies {
    implementation(project(":core-ai"))
    implementation(project(":core-rag"))
    implementation(project(":core-telemetry"))

    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")

    testImplementation(kotlin("test-junit"))
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.9.0")
}
