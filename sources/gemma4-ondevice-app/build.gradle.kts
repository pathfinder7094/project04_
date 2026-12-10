plugins {
    id("com.android.application") version "8.7.3" apply false
    kotlin("jvm") version "2.0.21" apply false
    kotlin("android") version "2.0.21" apply false
    kotlin("plugin.serialization") version "2.0.21" apply false
    kotlin("plugin.compose") version "2.0.21" apply false
}

// The exit predicate runs `testDevEmulatorDebugUnitTest` from the root; pure JVM modules
// have no flavors, so alias their `test` task to that name so it runs their JUnit suites too.
subprojects {
    plugins.withId("org.jetbrains.kotlin.jvm") {
        tasks.register("testDevEmulatorDebugUnitTest") { dependsOn("test") }
    }
}
