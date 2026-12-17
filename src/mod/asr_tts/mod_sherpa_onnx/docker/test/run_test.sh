#!/usr/bin/env bash
# Smoke test mod_sherpa_onnx in freeswitch_sherpa:test via loopback calls.
#   MODEL_DIR=/path/to/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 ./run_test.sh
set -e
cd "$(dirname "$0")"
: "${MODEL_DIR:?set MODEL_DIR to an extracted streaming zipformer model}"
IMG=${IMG:-freeswitch_sherpa:test}
C=sherpa_test_$$
# image's event_socket listens on the container IP (LOCAL_IPV4), not loopback
cli() { docker exec $C sh -c '/usr/local/freeswitch/bin/fs_cli -H $(hostname -I | cut -d" " -f1) -x "$1"' _ "$1"; }
trap 'docker rm -f $C >/dev/null 2>&1 || true' EXIT

docker run -d --name $C -e PUBLIC_IP=127.0.0.1 -e ESL_PORT=8021 \
  -v "$MODEL_DIR":/models:ro -v "$PWD":/tests:ro \
  -v "$PWD/sherpa_onnx.conf.xml":/usr/local/freeswitch/conf/autoload_configs/sherpa_onnx.conf.xml:ro \
  -v "$PWD/sherpa_test_context.xml":/usr/local/freeswitch/conf/dialplan/sherpa_test.xml:ro \
  --entrypoint bash "$IMG" -c "sed -i '/core_pattern/d' /entry.sh && exec /entry.sh" >/dev/null
for i in $(seq 60); do cli status >/dev/null 2>&1 && break; sleep 1; done
cli status >/dev/null || { docker logs $C 2>&1 | tail -20; exit 1; }
cli "load mod_sherpa_onnx"
cli "console loglevel debug" >/dev/null

# name|grammar|audio  (audio padded: 0.5s lead silence, 3s tail so endpoint fires)
TESTS="dictation_16k|dictation|/models/test_wavs/0.wav
dictation_8k|dictation|/models/test_wavs/8k.wav
grammar_match|ivr|/models/test_wavs/8k.wav
grammar_nomatch|yesno|/models/test_wavs/0.wav
noinput|yesno|silence_stream://6000"
while IFS='|' read -r name gram audio; do
  echo "=== $name (grammar=$gram audio=$(basename $audio))"
  cli "log CRIT === $name" >/dev/null
  cli "originate {origination_caller_id_name=$name}loopback/sherpa_$gram/sherpa_test &playback(file_string://silence_stream://500!$audio!silence_stream://3000)" >/dev/null
  sleep 1
  for i in $(seq 60); do [ "$(cli 'show calls count' | grep -o '^[0-9]*')" = "0" ] && break; sleep 1; done
done <<< "$TESTS"

docker logs $C 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > results.log || true
grep -E 'sherpa_onnx:|<interpretation|<instance>|<input|<raw>|ERR.*sherpa|=== ' results.log | grep -v 'SQL ERR'
