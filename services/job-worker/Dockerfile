FROM python:3.12-slim

WORKDIR /app

ARG C2PATOOL_VERSION=0.27.3
ARG C2PATOOL_SHA256=830a6a69e96c092b77ddcd2c6f37c3598300a6bce026ae224fdccff1ea9dd393
ARG C2PATOOL_ARCHIVE=c2patool-v0.27.3-x86_64-unknown-linux-gnu.tar.gz

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/* \
 && curl --fail --show-error --silent --location \
      --output "/tmp/${C2PATOOL_ARCHIVE}" \
      "https://github.com/contentauth/c2pa-rs/releases/download/c2patool-v${C2PATOOL_VERSION}/${C2PATOOL_ARCHIVE}" \
 && echo "${C2PATOOL_SHA256}  /tmp/${C2PATOOL_ARCHIVE}" | sha256sum --check --strict \
 && tar --extract --gzip --file "/tmp/${C2PATOOL_ARCHIVE}" --directory /tmp \
 && install --mode=0755 /tmp/c2patool/c2patool /usr/local/bin/c2patool \
 && rm -rf "/tmp/${C2PATOOL_ARCHIVE}" /tmp/c2patool

COPY services/job-worker/requirements.txt ./requirements.txt
RUN pip install --default-timeout=60 --no-cache-dir --requirement requirements.txt

COPY services/job-worker/worker.py services/job-worker/video.py services/job-worker/video_presets.py ./
COPY safety/__init__.py safety/provenance.py safety/video_provenance.py ./safety/

CMD ["python", "worker.py"]
