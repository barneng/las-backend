description = "Initial App for L.A.S. Backend Discovery Phase"

plugins {
    application
}

application {
    mainClass = "com.las.backend.app.MainKt"
}

tasks.test {
    useJUnitPlatform()
}
