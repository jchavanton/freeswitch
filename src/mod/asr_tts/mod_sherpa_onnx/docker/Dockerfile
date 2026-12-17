# Layer sherpa-onnx + mod_sherpa_onnx on top of an existing FreeSWITCH image
# whose /usr/src/freeswitch tree is already built from this branch's base
# (pass it as BASE_IMAGE, default freeswitch:latest).
# Build with ./build.sh (needs BuildKit named contexts for the conf file).
ARG BASE_IMAGE=freeswitch:latest
FROM ${BASE_IMAGE}

ARG SHERPA_ONNX_VERSION=2.0.4
ENV SHERPA_ONNX_PREFIX=/opt/sherpa-onnx

RUN mkdir -p ${SHERPA_ONNX_PREFIX}/include/sherpa-onnx/c-api \
 && curl -fsSL https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_ONNX_VERSION}/sherpa-onnx-v${SHERPA_ONNX_VERSION}-linux-x64-shared-no-tts-lib.tar.bz2 \
    | tar xjf - --strip-components=1 -C ${SHERPA_ONNX_PREFIX} \
 && curl -fsSL -o ${SHERPA_ONNX_PREFIX}/include/sherpa-onnx/c-api/c-api.h \
    https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v${SHERPA_ONNX_VERSION}/sherpa-onnx/c-api/c-api.h \
 && echo ${SHERPA_ONNX_PREFIX}/lib > /etc/ld.so.conf.d/sherpa-onnx.conf && ldconfig

COPY mod_sherpa_onnx.c /usr/src/freeswitch/src/mod/asr_tts/mod_sherpa_onnx/

# Direct compile against the already-built tree (no re-bootstrap/configure).
RUN cd /usr/src/freeswitch \
 && gcc -shared -fPIC -O2 -g -std=gnu99 -Wall -Wno-unused-parameter -Werror=implicit-function-declaration \
      -Isrc/include -Ilibs/libteletone/src -I/usr/src/libks/src/include -I${SHERPA_ONNX_PREFIX}/include \
      -o /usr/local/freeswitch/mod/mod_sherpa_onnx.so src/mod/asr_tts/mod_sherpa_onnx/mod_sherpa_onnx.c \
      -L/usr/local/freeswitch/lib -lfreeswitch \
      -L${SHERPA_ONNX_PREFIX}/lib -Wl,-rpath,${SHERPA_ONNX_PREFIX}/lib -lsherpa-onnx-c-api -lm \
 && ! ldd /usr/local/freeswitch/mod/mod_sherpa_onnx.so | grep -E '(sherpa|onnx).*not found'

COPY --from=conf sherpa_onnx.conf.xml /usr/local/freeswitch/conf/autoload_configs/
