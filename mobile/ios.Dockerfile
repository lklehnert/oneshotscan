FROM node:22-trixie-slim AS node
FROM rust:1-slim-trixie AS build
COPY --from=node /usr/local/ /usr/local/
RUN apt-get update && apt-get install -y --no-install-recommends curl python3 ca-certificates llvm-19 \
    && rm -rf /var/lib/apt/lists/*
ENV CI=1 EXPO_NO_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 PATH="/usr/lib/llvm-19/bin:$PATH"
WORKDIR /app/mobile
COPY mobile/package.json mobile/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . /app/
RUN npm run check && cargo test --locked --manifest-path pdf/Cargo.toml
RUN ./node_modules/.bin/expo prebuild --no-install --platform ios \
    && test -s ios/oneshotscan.xcodeproj/project.pbxproj
RUN python3 build-scanner.py ios --ios-step dependencies
RUN llvm-readobj --file-headers pdf/target/opencv-ios/libopencv2.a > /tmp/headers \
    && grep -q '^Arch: aarch64$' /tmp/headers
RUN rustup target add aarch64-apple-ios \
    && cargo check --locked --lib --manifest-path pdf/Cargo.toml --target aarch64-apple-ios
RUN ./node_modules/.bin/expo export:embed --platform ios --entry-file index.ts \
    --dev false --max-workers 3 --bundle-output /app/main.jsbundle --assets-dest /app/assets \
    && test -s /app/main.jsbundle

# The Mac installs its own Darwin binaries. Never export Linux node_modules.
FROM python:3.13-slim
WORKDIR /app/mobile
COPY --from=build --exclude=mobile/node_modules --exclude=mobile/.expo --exclude=mobile/pdf/target /app/ /app/
COPY --from=build --exclude=opencv2.framework/Versions/A/opencv2 /app/mobile/pdf/target/opencv-ios/ ./pdf/target/opencv-ios/
ENV ONESHOTSCAN_MODEL_DIR=/models
CMD ["sh", "-ec", "cp -R /app/. /out/ && cd /out/mobile && python3 -B build-scanner.py ios --ios-step models"]
