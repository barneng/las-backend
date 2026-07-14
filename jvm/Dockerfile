# syntax=docker/dockerfile:1

# ---- Build stage ----
FROM eclipse-temurin:21-jdk AS build
ARG MODULE
WORKDIR /src

# Warm the dependency cache using only build scripts (better layer caching).
COPY gradlew ./
COPY gradle ./gradle
COPY settings.gradle.kts build.gradle.kts gradle.properties ./
COPY pipeline/build.gradle.kts pipeline/build.gradle.kts
COPY inference/build.gradle.kts inference/build.gradle.kts
COPY messaging/build.gradle.kts messaging/build.gradle.kts
COPY api/build.gradle.kts api/build.gradle.kts
COPY worker/build.gradle.kts worker/build.gradle.kts
RUN ./gradlew --no-daemon :${MODULE}:dependencies || true

# Build the self-contained distribution.
COPY . .
RUN ./gradlew --no-daemon :${MODULE}:installDist

# ---- Runtime stage ----
FROM eclipse-temurin:21-jre AS runtime
ARG MODULE
ENV APP_MODULE=${MODULE}
WORKDIR /app
COPY --from=build /src/${MODULE}/build/install/${MODULE} /app
EXPOSE 8080
# Shell form + exec so the JVM becomes PID 1's child target and receives SIGTERM for graceful shutdown.
ENTRYPOINT exec /app/bin/$APP_MODULE
