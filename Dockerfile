# Build stage
FROM ubuntu:24.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake ninja-build g++ ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .
RUN cmake -S . -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DEML_WITH_GTEST=OFF -DEML_WITH_GBENCH=OFF \
      -DEML_BUILD_TESTS=OFF -DEML_BUILD_BENCHMARKS=OFF -DEML_BUILD_EXAMPLES=OFF \
    && cmake --build build

# Runtime stage: just the CLI + inference runtime
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /src/build/eml /usr/local/bin/eml
COPY --from=build /src/build/libeml_c.so /usr/local/lib/libeml_c.so

ENTRYPOINT ["eml"]
CMD ["help"]
