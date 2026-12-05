FROM eclipse-temurin:21-jdk-jammy@sha256:d8f38a1b0dd10ea48bfdd161614157d29ef6154ca86371446dcd54cadcda8faf AS arena
WORKDIR /opt/serpulo
COPY runtime/server-release.jar server.jar
COPY bridge/ /tmp/source/
RUN echo 'faeaf247a8b622de940181a96cb21cb20692d3c3da4e8ac3f79cb4af5059aa6c  server.jar' | sha256sum -c - \
    && javac -encoding UTF-8 -cp server.jar -d client /tmp/source/*.java \
    && jar xf server.jar maps/serpulo/fungalPass.msav maps/serpulo/infestedCanyons.msav maps/serpulo/extractionOutpost.msav maps/serpulo/saltFlats.msav
COPY runtime/start-server /opt/serpulo/start-server
USER 10001:10001
ENTRYPOINT ["/opt/serpulo/start-server"]

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS worker
COPY --from=arena /opt/java/openjdk /opt/java/openjdk
ENV JAVA_HOME=/opt/java/openjdk PATH="/opt/java/openjdk/bin:${PATH}" PYTHONPATH=/opt/serpulo PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
COPY runtime/sdk.py /opt/serpulo/sdk.py
USER 10001:10001
WORKDIR /work
CMD ["sleep", "infinity"]
