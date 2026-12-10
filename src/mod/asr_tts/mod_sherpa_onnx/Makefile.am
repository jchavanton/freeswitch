include $(top_srcdir)/build/modmake.rulesam
MODNAME=mod_sherpa_onnx

if HAVE_SHERPA_ONNX

mod_LTLIBRARIES = mod_sherpa_onnx.la
mod_sherpa_onnx_la_SOURCES  = mod_sherpa_onnx.c
mod_sherpa_onnx_la_CFLAGS   = $(AM_CFLAGS) $(SHERPA_ONNX_CFLAGS)
mod_sherpa_onnx_la_LIBADD   = $(switch_builddir)/libfreeswitch.la $(SHERPA_ONNX_LIBS)
mod_sherpa_onnx_la_LDFLAGS  = -avoid-version -module -no-undefined -shared

else
install: error
all: error
error:
	$(error sherpa-onnx C API not found; configure with --with-sherpa-onnx=DIR to build mod_sherpa_onnx)
endif
