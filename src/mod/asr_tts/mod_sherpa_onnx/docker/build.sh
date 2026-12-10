#!/usr/bin/env bash
# Build a local test image: freeswitch_sherpa:test (not pushed/retagged).
set -e
cd "$(dirname "$0")"
TAG=${TAG:-freeswitch_sherpa:test}
docker buildx build --load -t "$TAG" \
  --build-arg BASE_IMAGE=${BASE_IMAGE:-freeswitch:latest} \
  --build-context conf=../../../../../conf/vanilla/autoload_configs \
  -f Dockerfile ..
