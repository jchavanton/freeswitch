/*
 * FreeSWITCH Modular Media Switching Software Library / Soft-Switch Application
 *
 * Version: MPL 1.1
 *
 * The contents of this file are subject to the Mozilla Public License Version
 * 1.1 (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at
 * http://www.mozilla.org/MPL/
 *
 * Software distributed under the License is distributed on an "AS IS" basis,
 * WITHOUT WARRANTY OF ANY KIND, either express or implied. See the License
 * for the specific language governing rights and limitations under the
 * License.
 *
 * mod_sherpa_onnx.c -- in-process streaming ASR backed by the sherpa-onnx C API
 *
 * Design
 * ------
 *  - One SherpaOnnxOnlineRecognizer (model) is created at module load and
 *    shared; every ASR handle owns its own SherpaOnnxOnlineStream.
 *  - asr_feed runs on the channel's media thread, so it only queues the frame
 *    (at most 2 s of backlog, then it drops and counts). Each handle has a
 *    decode thread that runs the model, so a decode never delays the leg's
 *    audio. Result offsets (start-ms/end-ms) follow the audio the decode
 *    thread consumed, not wall time.
 *  - Grammars: the grammar argument is the path to a phrase-list JSON array
 *    (e.g. "<base>.vosk.json", Vosk word-list style). A sibling "<base>.tags.json" (phrase ->
 *    semantic tag) is loaded when present. sherpa-onnx has no strict
 *    word-list grammar, so recognition is open-vocabulary, the phrases are
 *    given to the stream as hotwords (modified_beam_search only), and the
 *    final hypothesis is mapped to the closest phrase by word edit distance.
 *    Below match-threshold the result is <nomatch/>.
 *  - Grammar "builtin:dictation" (or no grammar) returns the raw transcript.
 *
 * Usage:
 *   detect_speech sherpa_onnx /path/IVR_X.vosk.json ivr_x
 *   play_and_detect_speech prompt.wav detect:sherpa_onnx {no-input-timeout=5000}/path/IVR_X.vosk.json
 */

#include <switch.h>
#include <sherpa-onnx/c-api/c-api.h>
#include <math.h>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <errno.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

SWITCH_MODULE_LOAD_FUNCTION(mod_sherpa_onnx_load);
SWITCH_MODULE_SHUTDOWN_FUNCTION(mod_sherpa_onnx_shutdown);
SWITCH_MODULE_DEFINITION(mod_sherpa_onnx, mod_sherpa_onnx_load, mod_sherpa_onnx_shutdown, NULL);

#define DICTATION_GRAMMAR "builtin:dictation"

static struct {
	switch_memory_pool_t *pool;
	const SherpaOnnxOnlineRecognizer *recognizer;
	switch_mutex_t *decode_mutex;   /* only used when serialize_decode */
	switch_mutex_t *sessions_mutex;
	int sessions;                   /* open handles, each with its own decode thread */
	int max_sessions;               /* refuse asr_open past this many; 0: no limit */
	int decode_nice;                /* nice of the decode threads, which run SCHED_OTHER */

	/* model */
	char *encoder;
	char *decoder;
	char *joiner;
	char *tokens;
	char *provider;
	char *decoding_method;
	char *modeling_unit;   /* cjkchar | bpe | cjkchar+bpe; needed to tokenize hotwords */
	char *bpe_vocab;
	int num_threads;
	int feature_sample_rate;
	int feature_dim;
	int max_active_paths;
	int debug;

	/* endpointing (seconds, sherpa-onnx semantics) */
	float rule1_min_trailing_silence;
	float rule2_min_trailing_silence;
	float rule3_min_utterance_length;

	/* hotwords / matching */
	float hotwords_score;
	int hotwords_uppercase;
	float match_threshold;

	/* per-handle defaults (ms) */
	int no_input_timeout;
	int speech_timeout;
	int start_input_timers;

	int serialize_decode;
	int auto_resume;         /* keep listening after each result (continuous dictation) */
	int energy_threshold;       /* frame RMS (int16) counted as voiced */
	int min_voiced_ms;          /* voiced audio required before text counts as speech */
	int skip_silence;           /* do not feed the model unvoiced audio */
	int silence_preroll_ms;     /* unvoiced lead-in fed before the first voiced frame */
	int silence_hangover_ms;    /* unvoiced audio fed after the last voiced frame */
	int max_backlog_ms;         /* audio queued for the decoder before the leg reports overload */
	int max_listen_ms;          /* audio heard before the recognizer stops itself; 0: no limit */
	int core_resample;     /* 1: FS core resamples to feature rate; 0: sherpa-onnx does */
	char *grammar_dir;
} globals;

typedef enum {
	SOFLAG_READY        = (1 << 0),  /* accepting audio */
	SOFLAG_INPUT_TIMERS = (1 << 1),  /* no-input timer running */
	SOFLAG_SPEECH       = (1 << 2),  /* non-empty partial seen this utterance */
	SOFLAG_HAS_TEXT     = (1 << 3),
	SOFLAG_NOINPUT      = (1 << 4),
	SOFLAG_NOMATCH      = (1 << 5),
	SOFLAG_BARGE        = (1 << 6),
	SOFLAG_OVERLOAD     = (1 << 7)   /* overload result waiting to be collected */
} so_flag_t;

typedef struct {
	char *phrase;   /* as written in the grammar */
	char *tag;      /* semantic value, may be NULL */
	char **words;   /* normalized words */
	int nwords;
} so_phrase_t;

/* With auto-resume, the decode thread queues what the core's speech thread
 * collects: a barge-in (begin-speaking) or a finished result's XML. */
typedef struct so_event_s {
	int barge;
	char *xml;
	struct so_event_s *next;
} so_event_t;

typedef struct {
	uint32_t flags;
	switch_mutex_t *flag_mutex;
	switch_mutex_t *mutex;          /* guards stream + grammar */
	switch_memory_pool_t *pool;

	const SherpaOnnxOnlineStream *stream;
	int rate;

	char *grammar_name;
	so_phrase_t *phrases;
	int nphrases;
	char *hotwords;
	int dictation;

	switch_time_t timers_start;
	switch_time_t speech_start;

	int no_input_timeout;
	int speech_timeout;
	int start_input_timers;
	float match_threshold;
	int energy_threshold;
	int min_voiced_ms;
	int voiced_ms;              /* voiced audio seen in the current utterance */

	/* silence skipping: the gate opens on a voiced frame and closes after
	 * hangover_ms of unvoiced audio; while closed, frames go to the preroll ring */
	int skip_silence;
	int preroll_ms, hangover_ms;
	int gate_open;
	int gate_hang_ms;
	float *pre;
	size_t pre_cap, pre_len, pre_head;
	uint64_t skipped;               /* samples not fed to the model */
	int input_finished;             /* InputFinished was called: the stream takes no more audio */

	/* last final result */
	char *hyp;
	char *matched;
	char *tag;
	int confidence;

	float *fbuf;
	size_t fbuf_len;

	/* timing, in samples at so->rate since the handle opened */
	uint64_t samples;
	uint64_t utt_start, utt_end;   /* last result's first-text and endpoint offsets */
	/* asr_feed cost on the media thread */
	uint64_t feed_n, feed_us_total;
	switch_time_t feed_us_max;
	uint64_t feed_over5, feed_over10, feed_over20;

	/* Decode worker. asr_feed runs on the channel's media thread, so it only queues
	 * the frame; this thread runs the model. so->mutex guards the stream as before,
	 * q_mutex guards only the queue, so the media thread never waits on a decode. */
	switch_thread_t *worker;
	switch_mutex_t *q_mutex;
	switch_thread_cond_t *q_cond;
	int16_t *q;
	size_t q_len, q_cap, q_max;    /* samples */
	int has_slot;                  /* counted in globals.sessions until close */
	volatile int q_stop;           /* the worker also polls it between chunks, so a close never waits out a backlog */
	uint64_t q_skip;               /* samples dropped since the worker last ran */
	uint64_t q_dropped;            /* samples not decoded because the leg overloaded */
	volatile int overloaded;       /* the backlog passed q_max: decoding stopped for good */
	int overload_reported;         /* worker only */
	uint64_t overload_at;          /* samples fed when it did */
	size_t q_peak;
	uint64_t wsamples;             /* samples the worker has consumed: the clock for start-ms/end-ms. Written under q_mutex */
	uint64_t dec_n, dec_us_total;
	switch_time_t dec_us_max;

	switch_asr_handle_t *ah;
	so_event_t *ev_head, *ev_tail;  /* guarded by flag_mutex */

	/* The channel the handle listens on, when it was opened on a session's pool
	 * (detect_speech): its sherpa_onnx_* variables expose the decoder's lag. */
	switch_core_session_t *session;
	uint64_t lag_ms;                /* backlog when the last result was produced */
	uint64_t lag_peak_ms;           /* worst backlog any result was produced at */
} sherpa_t;

static void *SWITCH_THREAD_FUNC decode_worker(switch_thread_t *thread, void *obj);
static void worker_stop(sherpa_t *so);

/* ---------------------------------------------------------------- helpers */

/* lowercase ASCII, keep apostrophes and UTF-8 bytes, everything else -> space,
 * collapse runs of spaces, trim. Result allocated from pool. */
static char *normalize_text(switch_memory_pool_t *pool, const char *in)
{
	size_t len = strlen(in), i, o = 0;
	char *out = switch_core_alloc(pool, len + 1);
	int space = 1;

	for (i = 0; i < len; i++) {
		unsigned char c = (unsigned char) in[i];
		if (c >= 0x80 || isalnum(c) || c == '\'') {
			out[o++] = (char) (c < 0x80 ? tolower(c) : c);
			space = 0;
		} else if (!space) {
			out[o++] = ' ';
			space = 1;
		}
	}
	while (o > 0 && out[o - 1] == ' ') o--;
	out[o] = '\0';
	return out;
}

static int split_words(switch_memory_pool_t *pool, const char *norm, char ***words_out)
{
	char *dup = switch_core_strdup(pool, norm);
	char *argv[256] = { 0 };
	int argc = 0, i;
	char **words;

	if (!zstr(dup)) {
		argc = switch_separate_string(dup, ' ', argv, (sizeof(argv) / sizeof(argv[0])));
	}
	words = switch_core_alloc(pool, sizeof(char *) * (argc ? argc : 1));
	for (i = 0; i < argc; i++) words[i] = argv[i];
	*words_out = words;
	return argc;
}

/* word-level Levenshtein distance */
static int word_distance(char **a, int na, char **b, int nb)
{
	int *prev, *cur, i, j, d;

	if (!na) return nb;
	if (!nb) return na;

	prev = malloc(sizeof(int) * (nb + 1));
	cur = malloc(sizeof(int) * (nb + 1));
	switch_assert(prev && cur);

	for (j = 0; j <= nb; j++) prev[j] = j;
	for (i = 1; i <= na; i++) {
		cur[0] = i;
		for (j = 1; j <= nb; j++) {
			int cost = strcmp(a[i - 1], b[j - 1]) ? 1 : 0;
			int best = prev[j] + 1;
			if (cur[j - 1] + 1 < best) best = cur[j - 1] + 1;
			if (prev[j - 1] + cost < best) best = prev[j - 1] + cost;
			cur[j] = best;
		}
		memcpy(prev, cur, sizeof(int) * (nb + 1));
	}
	d = prev[nb];
	free(prev);
	free(cur);
	return d;
}

static char *xml_escape(const char *in)
{
	switch_stream_handle_t s = { 0 };
	const char *p;

	SWITCH_STANDARD_STREAM(s);
	for (p = in ? in : ""; *p; p++) {
		switch (*p) {
		case '&': s.write_function(&s, "&amp;"); break;
		case '<': s.write_function(&s, "&lt;"); break;
		case '>': s.write_function(&s, "&gt;"); break;
		case '"': s.write_function(&s, "&quot;"); break;
		default: s.write_function(&s, "%c", *p); break;
		}
	}
	return (char *) s.data;  /* caller frees */
}

static cJSON *load_json_file(const char *path)
{
	FILE *f;
	long sz;
	char *buf;
	cJSON *json = NULL;

	if (!(f = fopen(path, "rb"))) return NULL;
	fseek(f, 0, SEEK_END);
	sz = ftell(f);
	fseek(f, 0, SEEK_SET);
	if (sz > 0 && (buf = malloc(sz + 1))) {
		if (fread(buf, 1, sz, f) == (size_t) sz) {
			buf[sz] = '\0';
			json = cJSON_Parse(buf);
		}
		free(buf);
	}
	fclose(f);
	return json;
}

/* Must be called with so->mutex held. Hotwords are bound at stream creation,
 * so a new grammar means a new stream. */
static void stream_recreate(sherpa_t *so)
{
	if (so->stream) {
		SherpaOnnxDestroyOnlineStream(so->stream);
		so->stream = NULL;
	}
	if (!zstr(so->hotwords) && !strcasecmp(globals.decoding_method, "modified_beam_search")) {
		so->stream = SherpaOnnxCreateOnlineStreamWithHotwords(globals.recognizer, so->hotwords);
	} else {
		so->stream = SherpaOnnxCreateOnlineStream(globals.recognizer);
	}
	so->input_finished = 0;
}

static void decode_ready(sherpa_t *so)
{
	if (globals.serialize_decode) switch_mutex_lock(globals.decode_mutex);
	while (SherpaOnnxIsOnlineStreamReady(globals.recognizer, so->stream)) {
		SherpaOnnxDecodeOnlineStream(globals.recognizer, so->stream);
	}
	if (globals.serialize_decode) switch_mutex_unlock(globals.decode_mutex);
}

static void start_utterance(sherpa_t *so)
{
	if (so->input_finished) {
		/* Reset does not undo InputFinished, and audio after it throws out of
		 * the C API and takes the process down: start on a new stream */
		stream_recreate(so);
		so->input_finished = 0;
	} else if (so->stream) {
		SherpaOnnxOnlineStreamReset(globals.recognizer, so->stream);
	}
	switch_mutex_lock(so->flag_mutex);
	switch_clear_flag(so, SOFLAG_SPEECH | SOFLAG_HAS_TEXT | SOFLAG_NOINPUT | SOFLAG_NOMATCH | SOFLAG_BARGE);
	switch_set_flag(so, SOFLAG_READY);
	if (so->start_input_timers) {
		switch_set_flag(so, SOFLAG_INPUT_TIMERS);
		so->timers_start = switch_micro_time_now();
	}
	switch_mutex_unlock(so->flag_mutex);
	so->speech_start = 0;
	so->voiced_ms = 0;
}

/* Samples fed and not yet decoded, including what the worker has already taken
 * off the queue. Call with q_mutex held. */
static uint64_t undecoded(sherpa_t *so)
{
	return so->samples - so->wsamples;
}

/* How far behind real time the recognizer is, in ms. */
static uint64_t backlog_ms(sherpa_t *so)
{
	uint64_t n;

	if (!so->rate || !so->q_mutex) return 0;
	switch_mutex_lock(so->q_mutex);
	n = undecoded(so);
	switch_mutex_unlock(so->q_mutex);
	return n * 1000 / so->rate;
}

static void set_var_u64(sherpa_t *so, const char *name, uint64_t v)
{
	char buf[32];

	if (!so->session) return;
	switch_snprintf(buf, sizeof(buf), "%llu", (unsigned long long) v);
	switch_channel_set_variable(switch_core_session_get_channel(so->session), name, buf);
}

/* A result is about to be produced: note how late it is, on the result and on
 * the channel (sherpa_onnx_lag_ms, sherpa_onnx_lag_peak_ms), so a live call
 * can be watched with uuid_getvar and a finished one read from its hangup. */
static void note_lag(sherpa_t *so)
{
	so->lag_ms = backlog_ms(so);
	if (so->lag_ms > so->lag_peak_ms) so->lag_peak_ms = so->lag_ms;
	set_var_u64(so, "sherpa_onnx_lag_ms", so->lag_ms);
	set_var_u64(so, "sherpa_onnx_lag_peak_ms", so->lag_peak_ms);
}

static char *text_xml(sherpa_t *so)
{
	const char *gname = switch_str_nil(so->grammar_name);
	char *input = xml_escape(so->matched);
	char *instance = xml_escape(so->tag ? so->tag : so->matched);
	char *raw = xml_escape(so->hyp);
	char *xml = switch_mprintf("<?xml version=\"1.0\"?>\n"
							   "<result grammar=\"%s\">\n"
							   "  <interpretation grammar=\"%s\" confidence=\"%d\" start-ms=\"%llu\" end-ms=\"%llu\" lag-ms=\"%llu\">\n"
							   "    <instance>%s</instance>\n"
							   "    <input mode=\"speech\">%s</input>\n"
							   "    <raw>%s</raw>\n"
							   "  </interpretation>\n"
							   "</result>\n", gname, gname, so->confidence, (unsigned long long) (so->utt_start * 1000 / so->rate),
							   (unsigned long long) (so->utt_end * 1000 / so->rate), (unsigned long long) so->lag_ms, instance, input, raw);
	switch_safe_free(input);
	switch_safe_free(instance);
	switch_safe_free(raw);
	return xml;
}

static char *nomatch_xml(sherpa_t *so)
{
	char *raw = xml_escape(so->hyp);
	char *xml = switch_mprintf("<?xml version=\"1.0\"?>\n"
							   "<result grammar=\"%s\">\n"
							   "  <interpretation>\n"
							   "    <input mode=\"speech\"><nomatch/></input>\n"
							   "    <raw>%s</raw>\n"
							   "  </interpretation>\n"
							   "</result>\n", switch_str_nil(so->grammar_name), raw);
	switch_safe_free(raw);
	return xml;
}

/* The decoder fell max-backlog-ms behind and stopped: nothing after offset-ms was heard. */
static char *overload_xml(sherpa_t *so)
{
	return switch_mprintf("<?xml version=\"1.0\"?>\n"
						  "<result grammar=\"%s\">\n"
						  "  <interpretation offset-ms=\"%llu\">\n"
						  "    <input mode=\"speech\"><overload/></input>\n"
						  "  </interpretation>\n"
						  "</result>\n", switch_str_nil(so->grammar_name),
						  (unsigned long long) (so->rate ? so->overload_at * 1000 / so->rate : 0));
}

static void event_push(sherpa_t *so, int barge, char *xml);
static int continuous(sherpa_t *so);

/* Runs on the decode worker once the leg has overloaded: stop listening and
 * hand the core one overload result, the last this handle produces. */
static void report_overload(sherpa_t *so)
{
	switch_mutex_lock(so->flag_mutex);
	switch_clear_flag(so, SOFLAG_READY | SOFLAG_INPUT_TIMERS);
	switch_mutex_unlock(so->flag_mutex);
	if (continuous(so)) {
		event_push(so, 0, overload_xml(so));
	} else {
		switch_set_flag_locked(so, SOFLAG_OVERLOAD);
	}
}

static void event_push(sherpa_t *so, int barge, char *xml)
{
	so_event_t *e = calloc(1, sizeof(*e));

	if (!e) {
		switch_safe_free(xml);
		return;
	}
	e->barge = barge;
	e->xml = xml;
	switch_mutex_lock(so->flag_mutex);
	if (so->ev_tail) so->ev_tail->next = e; else so->ev_head = e;
	so->ev_tail = e;
	switch_mutex_unlock(so->flag_mutex);
}

static so_event_t *event_pop(sherpa_t *so)
{
	so_event_t *e;

	switch_mutex_lock(so->flag_mutex);
	if ((e = so->ev_head)) {
		so->ev_head = e->next;
		if (!so->ev_head) so->ev_tail = NULL;
	}
	switch_mutex_unlock(so->flag_mutex);
	return e;
}

static int continuous(sherpa_t *so)
{
	return so->ah && switch_test_flag(so->ah, SWITCH_ASR_FLAG_AUTO_RESUME);
}

/* Map a final transcript onto the grammar. Sets HAS_TEXT or NOMATCH. */
static void finalize_result(sherpa_t *so, const char *text)
{
	char *norm = normalize_text(so->pool, text);
	char **hw;
	int nhw = split_words(so->pool, norm, &hw);
	int i, best = -1;
	float best_score = -1.0f;

	so->hyp = switch_core_strdup(so->pool, text);
	so->utt_end = so->wsamples;
	note_lag(so);
	so->matched = NULL;
	so->tag = NULL;
	so->confidence = 0;

	if (so->dictation || !so->nphrases) {
		so->matched = so->hyp;
		so->confidence = 100;
	} else {
		for (i = 0; i < so->nphrases; i++) {
			int n = nhw > so->phrases[i].nwords ? nhw : so->phrases[i].nwords;
			float score = n ? 1.0f - (float) word_distance(hw, nhw, so->phrases[i].words, so->phrases[i].nwords) / (float) n : 0.0f;
			if (score > best_score) {
				best_score = score;
				best = i;
				if (score >= 1.0f) break;
			}
		}
		if (best >= 0 && best_score >= so->match_threshold) {
			so->matched = so->phrases[best].phrase;
			so->tag = so->phrases[best].tag;
			so->confidence = (int) (best_score * 100.0f + 0.5f);
		}
	}

	switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_DEBUG, "sherpa_onnx: hyp chars=%d matched=%s score=%d best_score=%.2f threshold=%.2f\n",
					  (int) strlen(switch_str_nil(so->hyp)), so->matched ? "yes" : "no", so->confidence, best_score, so->match_threshold);

	switch_mutex_lock(so->flag_mutex);
	switch_clear_flag(so, SOFLAG_READY | SOFLAG_INPUT_TIMERS);
	/* Continuous mode publishes through the event queue only. Raising the flag
	 * there too let the speech thread, polling every frame, collect the result
	 * from the flag before the worker queued it, and report it twice. */
	if (!continuous(so)) switch_set_flag(so, so->matched ? SOFLAG_HAS_TEXT : SOFLAG_NOMATCH);
	switch_mutex_unlock(so->flag_mutex);
}

/* ------------------------------------------------------------ ASR interface */

/* Every handle has a decode thread, and the model costs the same CPU on every one.
 * Past max-sessions a new recognizer is refused, so a burst cannot take the CPU from
 * the rest of the host; the call goes on without detection. */
static int session_take(void)
{
	int ok;

	switch_mutex_lock(globals.sessions_mutex);
	ok = !globals.max_sessions || globals.sessions < globals.max_sessions;
	if (ok) globals.sessions++;
	switch_mutex_unlock(globals.sessions_mutex);
	return ok;
}

static void session_release(sherpa_t *so)
{
	if (!so || !so->has_slot) return;
	so->has_slot = 0;
	switch_mutex_lock(globals.sessions_mutex);
	globals.sessions--;
	switch_mutex_unlock(globals.sessions_mutex);
}

static switch_status_t sherpa_asr_open(switch_asr_handle_t *ah, const char *codec, int rate, const char *dest, switch_asr_flag_t *flags)
{
	sherpa_t *so;
	switch_core_session_t *session = switch_core_memory_pool_get_data(ah->memory_pool, "__session");

	if (!session_take()) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_WARNING, "sherpa_onnx: refused, %d recognizers open (max-sessions)\n", globals.max_sessions);
		if (session) switch_channel_set_variable(switch_core_session_get_channel(session), "sherpa_onnx_refused", "true");
		return SWITCH_STATUS_FALSE;
	}
	if (!(so = switch_core_alloc(ah->memory_pool, sizeof(*so)))) {
		switch_mutex_lock(globals.sessions_mutex);
		globals.sessions--;
		switch_mutex_unlock(globals.sessions_mutex);
		return SWITCH_STATUS_MEMERR;
	}
	so->has_slot = 1;
	so->pool = ah->memory_pool;
	so->session = session;
	switch_mutex_init(&so->flag_mutex, SWITCH_MUTEX_NESTED, ah->memory_pool);
	switch_mutex_init(&so->mutex, SWITCH_MUTEX_NESTED, ah->memory_pool);
	ah->private_info = so;
	so->ah = ah;

	/* Ask the core to deliver audio at the model's feature rate: when
	 * native_rate != samplerate (the session read rate), switch_core_asr_feed()
	 * resamples before calling asr_feed. Setting ah->rate alone does NOT
	 * resample, so a 48k opus leg would otherwise arrive here as 48k. */
	if (globals.core_resample) {
		ah->native_rate = globals.feature_sample_rate;
		ah->rate = globals.feature_sample_rate;
		so->rate = globals.feature_sample_rate;
	} else {
		/* hand sherpa-onnx the session rate; it resamples internally */
		so->rate = rate;
	}
	if (rate != globals.feature_sample_rate) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_DEBUG, "sherpa_onnx: resampling %d -> %d in %s\n",
						  rate, globals.feature_sample_rate, globals.core_resample ? "FreeSWITCH core" : "sherpa-onnx");
	}
	ah->codec = switch_core_strdup(ah->memory_pool, "L16");
	if (globals.auto_resume) switch_set_flag(ah, SWITCH_ASR_FLAG_AUTO_RESUME);

	so->no_input_timeout = globals.no_input_timeout;
	so->speech_timeout = globals.speech_timeout;
	so->start_input_timers = globals.start_input_timers;
	so->match_threshold = globals.match_threshold;
	so->energy_threshold = globals.energy_threshold;
	so->min_voiced_ms = globals.min_voiced_ms;
	so->skip_silence = globals.skip_silence;
	so->preroll_ms = globals.silence_preroll_ms;
	so->hangover_ms = globals.silence_hangover_ms;
	so->gate_open = 0;

	switch_mutex_lock(so->mutex);
	stream_recreate(so);
	switch_mutex_unlock(so->mutex);

	if (!so->stream) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "sherpa_onnx: failed to create stream\n");
		session_release(so);
		return SWITCH_STATUS_FALSE;
	}

	switch_mutex_init(&so->q_mutex, SWITCH_MUTEX_NESTED, ah->memory_pool);
	switch_thread_cond_create(&so->q_cond, ah->memory_pool);
	/* The decoder may fall behind, but it never skips audio: a phrase with holes in
	 * it decodes as fragments that read as other words. Past max_backlog_ms the
	 * leg gives up and reports overload instead. */
	so->q_max = (size_t) so->rate * (size_t) (globals.max_backlog_ms > 0 ? globals.max_backlog_ms : 60000) / 1000;
	{
		switch_threadattr_t *attr = NULL;
		switch_threadattr_create(&attr, ah->memory_pool);
		switch_threadattr_stacksize_set(attr, 1024 * 1024);
		if (switch_thread_create(&so->worker, attr, decode_worker, so, ah->memory_pool) != SWITCH_STATUS_SUCCESS) {
			switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "sherpa_onnx: failed to start the decode thread\n");
			so->worker = NULL;
			switch_mutex_lock(so->mutex);
			if (so->stream) {
				SherpaOnnxDestroyOnlineStream(so->stream);
				so->stream = NULL;
			}
			switch_mutex_unlock(so->mutex);
			session_release(so);
			return SWITCH_STATUS_FALSE;
		}
	}
	return SWITCH_STATUS_SUCCESS;
}

static switch_status_t sherpa_asr_load_grammar(switch_asr_handle_t *ah, const char *grammar, const char *name)
{
	sherpa_t *so = (sherpa_t *) ah->private_info;
	char *path = NULL, *tags_path = NULL, *p;
	cJSON *jphrases = NULL, *jtags = NULL, *item;
	switch_stream_handle_t hw = { 0 };
	int n, i = 0;

	so->grammar_name = switch_core_strdup(so->pool, zstr(name) ? "default" : name);
	so->dictation = 0;
	so->phrases = NULL;
	so->nphrases = 0;
	so->hotwords = NULL;

	if (zstr(grammar) || !strcasecmp(grammar, DICTATION_GRAMMAR)) {
		so->dictation = 1;
		goto done;
	}

	if (switch_is_file_path(grammar)) {
		path = switch_core_strdup(so->pool, grammar);
	} else {
		path = switch_core_sprintf(so->pool, "%s%s%s", globals.grammar_dir, SWITCH_PATH_SEPARATOR, grammar);
	}

	if (!(jphrases = load_json_file(path)) || !cJSON_IsArray(jphrases)) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "sherpa_onnx: cannot load phrase list %s (expect JSON array of strings)\n", path);
		if (jphrases) cJSON_Delete(jphrases);
		return SWITCH_STATUS_FALSE;
	}

	/* <base>.vosk.json -> <base>.tags.json ; otherwise <file>.tags.json */
	tags_path = switch_core_strdup(so->pool, path);
	if ((p = strstr(tags_path, ".vosk.json")) && !p[strlen(".vosk.json")]) {
		*p = '\0';
	} else if ((p = strrchr(tags_path, '.')) && !strcasecmp(p, ".json")) {
		*p = '\0';
	}
	tags_path = switch_core_sprintf(so->pool, "%s.tags.json", tags_path);
	if ((jtags = load_json_file(tags_path)) && !cJSON_IsObject(jtags)) {
		cJSON_Delete(jtags);
		jtags = NULL;
	}

	n = cJSON_GetArraySize(jphrases);
	so->phrases = switch_core_alloc(so->pool, sizeof(so_phrase_t) * (n ? n : 1));
	SWITCH_STANDARD_STREAM(hw);

	cJSON_ArrayForEach(item, jphrases) {
		so_phrase_t *ph;
		cJSON *t;

		if (!cJSON_IsString(item) || zstr(item->valuestring)) continue;
		ph = &so->phrases[i++];
		ph->phrase = switch_core_strdup(so->pool, item->valuestring);
		ph->nwords = split_words(so->pool, normalize_text(so->pool, ph->phrase), &ph->words);
		if (jtags && (t = cJSON_GetObjectItem(jtags, ph->phrase)) && cJSON_IsString(t)) {
			ph->tag = switch_core_strdup(so->pool, t->valuestring);
		}

		/* sherpa-onnx hotwords string: phrases separated by '/' */
		if (ph->nwords) {
			char *h = switch_core_strdup(so->pool, normalize_text(so->pool, ph->phrase));
			if (globals.hotwords_uppercase) {
				for (p = h; *p; p++) *p = (char) toupper((unsigned char) *p);
			}
			hw.write_function(&hw, "%s%s", hw.data && *(char *) hw.data ? "/" : "", h);
		}
	}
	so->nphrases = i;
	if (hw.data && *(char *) hw.data) {
		so->hotwords = switch_core_strdup(so->pool, (char *) hw.data);
	}
	switch_safe_free(hw.data);

	switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_INFO, "sherpa_onnx: grammar '%s' loaded from %s: %d phrases, tags %s\n",
					  so->grammar_name, path, so->nphrases, jtags ? tags_path : "(none)");

	cJSON_Delete(jphrases);
	if (jtags) cJSON_Delete(jtags);

done:
	switch_mutex_lock(so->mutex);
	stream_recreate(so);
	if (so->stream) start_utterance(so);
	switch_mutex_unlock(so->mutex);

	return so->stream ? SWITCH_STATUS_SUCCESS : SWITCH_STATUS_FALSE;
}

static switch_status_t sherpa_asr_unload_grammar(switch_asr_handle_t *ah, const char *name)
{
	return SWITCH_STATUS_SUCCESS;
}

static switch_status_t sherpa_asr_close(switch_asr_handle_t *ah, switch_asr_flag_t *flags)
{
	sherpa_t *so = (sherpa_t *) ah->private_info;

	switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_INFO, "sherpa_onnx: feed stats audio_ms=%llu frames=%llu total_us=%llu max_us=%llu over5ms=%llu over10ms=%llu over20ms=%llu\n",
					  (unsigned long long) (so->rate ? so->samples * 1000 / so->rate : 0), (unsigned long long) so->feed_n, (unsigned long long) so->feed_us_total,
					  (unsigned long long) so->feed_us_max, (unsigned long long) so->feed_over5, (unsigned long long) so->feed_over10, (unsigned long long) so->feed_over20);

	worker_stop(so);
	switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_INFO, "sherpa_onnx: worker stats batches=%llu total_us=%llu max_us=%llu backlog_peak_ms=%llu dropped_ms=%llu overload=%d\n",
					  (unsigned long long) so->dec_n, (unsigned long long) so->dec_us_total, (unsigned long long) so->dec_us_max,
					  (unsigned long long) (so->rate ? so->q_peak * 1000 / so->rate : 0), (unsigned long long) (so->rate ? so->q_dropped * 1000 / so->rate : 0), so->overloaded);
	/* The leg's decoder stats, for its hangup event and CDR: how far behind it
	 * fell (q_peak covers stretches no result came out of), what it decoded and
	 * what that cost, and whether it overloaded. */
	if (so->rate) {
		uint64_t peak = (uint64_t) so->q_peak * 1000 / so->rate;
		set_var_u64(so, "sherpa_onnx_lag_peak_ms", peak > so->lag_peak_ms ? peak : so->lag_peak_ms);
		set_var_u64(so, "sherpa_onnx_audio_ms", so->samples * 1000 / so->rate);
		set_var_u64(so, "sherpa_onnx_skipped_silence_ms", so->skipped * 1000 / so->rate);
		set_var_u64(so, "sherpa_onnx_decode_ms", so->dec_us_total / 1000);
		set_var_u64(so, "sherpa_onnx_overload", so->overloaded ? 1 : 0);
	}
	if (so->skip_silence) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_INFO, "sherpa_onnx: silence skipped_ms=%llu of audio_ms=%llu\n",
						  (unsigned long long) (so->rate ? so->skipped * 1000 / so->rate : 0), (unsigned long long) (so->rate ? so->wsamples * 1000 / so->rate : 0));
	}

	switch_mutex_lock(so->mutex);
	if (so->stream) {
		SherpaOnnxDestroyOnlineStream(so->stream);
		so->stream = NULL;
	}
	switch_safe_free(so->q);
	{
		so_event_t *e;
		while ((e = event_pop(so))) {
			switch_safe_free(e->xml);
			free(e);
		}
	}
	so->q_len = so->q_cap = 0;
	switch_safe_free(so->fbuf);
	so->fbuf_len = 0;
	switch_safe_free(so->pre);
	so->pre_cap = so->pre_len = so->pre_head = 0;
	switch_mutex_unlock(so->mutex);

	switch_clear_flag_locked(so, SOFLAG_READY);
	switch_set_flag(ah, SWITCH_ASR_FLAG_CLOSED);
	session_release(so);
	return SWITCH_STATUS_SUCCESS;
}

/* Runs on the decode worker: one chunk of audio through the model. */
/* Keep the last preroll_ms of unvoiced audio while the gate is closed. */
static void preroll_push(sherpa_t *so, const float *x, size_t n)
{
	size_t cap = (size_t) so->rate * (so->preroll_ms > 0 ? so->preroll_ms : 0) / 1000, i;

	if (!cap) return;
	if (so->pre_cap != cap) {
		float *nb = realloc(so->pre, sizeof(float) * cap);
		if (!nb) return;
		so->pre = nb;
		so->pre_cap = cap;
		so->pre_len = so->pre_head = 0;
	}
	for (i = 0; i < n; i++) {
		so->pre[(so->pre_head + so->pre_len) % cap] = x[i];
		if (so->pre_len < cap) so->pre_len++;
		else so->pre_head = (so->pre_head + 1) % cap;
	}
}

/* Feed the ring to the model, oldest first, and empty it. */
static void preroll_flush(sherpa_t *so)
{
	size_t first;

	if (!so->pre_len) return;
	first = so->pre_cap - so->pre_head;
	if (first > so->pre_len) first = so->pre_len;
	SherpaOnnxOnlineStreamAcceptWaveform(so->stream, so->rate, so->pre + so->pre_head, (int32_t) first);
	if (so->pre_len > first) {
		SherpaOnnxOnlineStreamAcceptWaveform(so->stream, so->rate, so->pre, (int32_t) (so->pre_len - first));
	}
	so->skipped -= so->pre_len;
	so->pre_len = so->pre_head = 0;
}

static void process_audio(sherpa_t *so, const int16_t *pcm, size_t n)
{
	size_t i;
	const SherpaOnnxOnlineRecognizerResult *r = NULL;
	switch_time_t now;
	int endpoint, voiced, gate_close = 0;

	switch_mutex_lock(so->q_mutex);
	so->wsamples += n;
	switch_mutex_unlock(so->q_mutex);
	if (!switch_test_flag(so, SOFLAG_READY) || !n) return;

	switch_mutex_lock(so->mutex);
	if (!so->stream) goto end;

	if (so->fbuf_len < n) {
		float *nb = realloc(so->fbuf, sizeof(float) * n);
		if (!nb) goto end;
		so->fbuf = nb;
		so->fbuf_len = n;
	}
	{
		double sumsq = 0;
		for (i = 0; i < n; i++) {
			so->fbuf[i] = (float) pcm[i] / 32768.0f;
			sumsq += (double) pcm[i] * pcm[i];
		}
		voiced = sqrt(sumsq / n) >= so->energy_threshold;
		if (voiced) {
			so->voiced_ms += (int) (n * 1000 / so->rate);
		}
	}

	if (so->skip_silence) {
		/* Silence costs the model as much as speech. Skip it, but keep enough
		 * on both sides that the model hears onsets and its own endpoint. */
		if (!so->gate_open) {
			if (!voiced) {
				preroll_push(so, so->fbuf, n);
				so->skipped += n;
				goto timers;
			}
			preroll_flush(so);
			so->gate_open = 1;
			so->gate_hang_ms = 0;
		} else if (voiced) {
			so->gate_hang_ms = 0;
		} else {
			so->gate_hang_ms += (int) (n * 1000 / so->rate);
			gate_close = so->gate_hang_ms >= so->hangover_ms;
		}
	}

	SherpaOnnxOnlineStreamAcceptWaveform(so->stream, so->rate, so->fbuf, (int32_t) n);
	decode_ready(so);

	now = switch_micro_time_now();
	r = SherpaOnnxGetOnlineStreamResult(globals.recognizer, so->stream);

	if (r && !zstr(r->text) && !switch_test_flag(so, SOFLAG_SPEECH) && so->voiced_ms == 0) {
		/* text out of line noise / comfort noise: the model hallucinated, drop it */
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_DEBUG, "sherpa_onnx: discarding %d chars (no voiced audio)\n", (int) strlen(r->text));
		SherpaOnnxOnlineStreamReset(globals.recognizer, so->stream);
		SherpaOnnxDestroyOnlineRecognizerResult(r);
		r = NULL;
	}

	if (r && !zstr(r->text) && !switch_test_flag(so, SOFLAG_SPEECH) && so->voiced_ms >= so->min_voiced_ms) {
		/* first words: stop no-input timer and signal barge-in */
		switch_mutex_lock(so->flag_mutex);
		switch_set_flag(so, continuous(so) ? SOFLAG_SPEECH : SOFLAG_SPEECH | SOFLAG_BARGE);
		switch_clear_flag(so, SOFLAG_INPUT_TIMERS);
		switch_mutex_unlock(so->flag_mutex);
		so->speech_start = now;
		so->utt_start = so->wsamples;
		if (continuous(so)) event_push(so, 1, NULL);
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_DEBUG, "sherpa_onnx: speech start\n");
	}

	endpoint = SherpaOnnxOnlineStreamIsEndpoint(globals.recognizer, so->stream);

	if (switch_test_flag(so, SOFLAG_SPEECH)) {
		/* audio time, so the cut does not depend on how the decode thread batches */
		int max_speech = so->speech_timeout > 0 && (so->wsamples - so->utt_start) * 1000 / so->rate >= (uint64_t) so->speech_timeout;
		/* The gate closing ends the utterance too: no more audio is coming for
		 * it, and the hangover has already pushed the words through the model. */
		if (endpoint || max_speech || gate_close) {
			if (max_speech && !endpoint) {
				/* flush whatever is left in the model's lookahead */
				SherpaOnnxOnlineStreamInputFinished(so->stream);
				so->input_finished = 1;
				decode_ready(so);
				if (r) SherpaOnnxDestroyOnlineRecognizerResult(r);
				r = SherpaOnnxGetOnlineStreamResult(globals.recognizer, so->stream);
			}
			finalize_result(so, r && r->text ? r->text : "");
			if (continuous(so)) {
				/* Queue the result and restart on this frame, so where the next
				 * utterance starts depends only on the audio, not on when the
				 * speech thread collects the result. */
				event_push(so, 0, so->matched ? text_xml(so) : nomatch_xml(so));
				start_utterance(so);
			}
		}
	} else {
		if (endpoint || gate_close) {
			/* rule1 fired on leading silence, or the gate closed on noise that made
			 * no words: keep listening on a clean state */
			switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_DEBUG, "sherpa_onnx: endpoint before speech (chars=%d voiced=%dms), resetting stream\n",
							  r && r->text ? (int) strlen(r->text) : 0, so->voiced_ms);
			SherpaOnnxOnlineStreamReset(globals.recognizer, so->stream);
			so->voiced_ms = 0;
		}
	}
	if (gate_close) so->gate_open = 0;

timers:
	if (!switch_test_flag(so, SOFLAG_SPEECH) && switch_test_flag(so, SOFLAG_INPUT_TIMERS) && so->no_input_timeout > 0 &&
		(switch_micro_time_now() - so->timers_start) / 1000 >= so->no_input_timeout) {
		switch_mutex_lock(so->flag_mutex);
		switch_clear_flag(so, SOFLAG_READY | SOFLAG_INPUT_TIMERS);
		switch_set_flag(so, SOFLAG_NOINPUT);
		switch_mutex_unlock(so->flag_mutex);
	}

	if (r) SherpaOnnxDestroyOnlineRecognizerResult(r);

end:
	switch_mutex_unlock(so->mutex);
}

static void *SWITCH_THREAD_FUNC decode_worker(switch_thread_t *thread, void *obj)
{
	sherpa_t *so = (sherpa_t *) obj;
	int16_t *buf = NULL;
	size_t cap = 0, n, off, chunk = so->rate / 50 ? so->rate / 50 : 160;   /* 20 ms, as the media bug delivers it */
	switch_time_t t0, d;

#ifdef __linux__
	/* FreeSWITCH runs realtime (SCHED_FIFO) and its threads inherit that.
	 * Decoding is the heaviest work in the process and is not latency bound:
	 * left at FIFO it preempts the media threads, and RTP timing suffers
	 * once the cores are busy. Run it at normal priority instead, at
	 * decode-nice (-10 by default): below the realtime media threads, so RTP
	 * is never delayed, and ahead of the host's other normal work (packet
	 * capture, the control API), which does not need to be realtime.
	 * max-sessions bounds how much of the CPU that can take. */
	{
		struct sched_param sp = { 0 };
		int rc = pthread_setschedparam(pthread_self(), SCHED_OTHER, &sp);
		if (rc) {
			switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_WARNING, "sherpa_onnx: could not leave realtime priority: %s\n", strerror(rc));
		} else if (setpriority(PRIO_PROCESS, (id_t) syscall(SYS_gettid), globals.decode_nice)) {
			switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_WARNING, "sherpa_onnx: could not set nice %d: %s\n", globals.decode_nice, strerror(errno));
		}
	}
#endif

	switch_mutex_lock(so->q_mutex);
	for (;;) {
		while (!so->q_len && !so->q_stop && !(so->overloaded && !so->overload_reported)) {
			switch_thread_cond_wait(so->q_cond, so->q_mutex);
		}
		if (so->q_stop) break;
		if (cap < so->q_len) {
			int16_t *nb = realloc(buf, so->q_len * sizeof(int16_t));
			if (!nb) { so->wsamples += so->q_len; so->q_len = 0; continue; }
			buf = nb;
			cap = so->q_len;
		}
		n = so->q_len;
		memcpy(buf, so->q, n * sizeof(int16_t));
		so->q_len = 0;
		so->wsamples += so->q_skip;
		so->q_skip = 0;
		switch_mutex_unlock(so->q_mutex);

		t0 = switch_time_now();
		for (off = 0; off < n && !so->overloaded && !so->q_stop; off += chunk) {
			process_audio(so, buf + off, n - off < chunk ? n - off : chunk);
		}
		if (so->overloaded && !so->overload_reported) {
			so->overload_reported = 1;
			if (switch_test_flag(so, SOFLAG_READY)) report_overload(so);
		}
		d = switch_time_now() - t0;
		so->dec_n++;
		so->dec_us_total += d;
		if (d > so->dec_us_max) so->dec_us_max = d;

		switch_mutex_lock(so->q_mutex);
	}
	switch_mutex_unlock(so->q_mutex);
	switch_safe_free(buf);
	return NULL;
}

static void worker_stop(sherpa_t *so)
{
	switch_status_t st;

	if (!so->worker) return;
	switch_mutex_lock(so->q_mutex);
	so->q_stop = 1;
	switch_thread_cond_signal(so->q_cond);
	switch_mutex_unlock(so->q_mutex);
	switch_thread_join(&st, so->worker);
	so->worker = NULL;
}

static switch_status_t sherpa_asr_feed(switch_asr_handle_t *ah, void *data, unsigned int len, switch_asr_flag_t *flags)
{
	sherpa_t *so = (sherpa_t *) ah->private_info;
	switch_time_t t0 = switch_time_now(), d;
	size_t n = len / sizeof(int16_t);

	if (switch_test_flag(ah, SWITCH_ASR_FLAG_CLOSED)) return SWITCH_STATUS_BREAK;
	if (!n || !so->worker) return SWITCH_STATUS_SUCCESS;
	/* A failed feed makes the core remove the bug on the media thread. Stopping from outside
	 * (uuid_broadcast, sched_broadcast) suspends a bridged call and drops its audio meanwhile. */
	if (globals.max_listen_ms > 0 && so->rate && so->samples * 1000 / so->rate >= (uint64_t) globals.max_listen_ms) return SWITCH_STATUS_BREAK;

	switch_mutex_lock(so->q_mutex);
	so->samples += n;
	if (so->overloaded || undecoded(so) > so->q_max) {
		/* The worker is more than q_max behind. Skipping audio would leave holes in
		 * the words, so stop instead: what is queued is discarded, nothing more is
		 * decoded, and the worker reports overload. */
		if (!so->overloaded) {
			so->overloaded = 1;
			so->overload_at = so->samples - n;
			so->q_dropped += so->q_len;
			so->q_len = 0;
			switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_WARNING, "sherpa_onnx: decoder %llu ms behind, detection stopped (overload)\n",
							  (unsigned long long) (so->rate ? so->q_max * 1000 / so->rate : 0));
		}
		so->q_dropped += n;
	} else {
		if (so->q_cap < so->q_len + n) {
			size_t nc = (so->q_len + n) * 2;
			int16_t *nb = realloc(so->q, nc * sizeof(int16_t));
			if (nb) { so->q = nb; so->q_cap = nc; }
		}
		if (so->q_cap >= so->q_len + n) {
			memcpy(so->q + so->q_len, data, n * sizeof(int16_t));
			so->q_len += n;
			if (undecoded(so) > so->q_peak) so->q_peak = undecoded(so);
		} else {
			so->q_dropped += n;
			so->q_skip += n;
		}
	}
	switch_thread_cond_signal(so->q_cond);
	switch_mutex_unlock(so->q_mutex);

	d = switch_time_now() - t0;
	so->feed_n++;
	so->feed_us_total += d;
	if (d > so->feed_us_max) so->feed_us_max = d;
	if (d > 5000) so->feed_over5++;
	if (d > 10000) so->feed_over10++;
	if (d > 20000) so->feed_over20++;
	return SWITCH_STATUS_SUCCESS;
}

static switch_status_t sherpa_asr_pause(switch_asr_handle_t *ah)
{
	sherpa_t *so = (sherpa_t *) ah->private_info;
	switch_clear_flag_locked(so, SOFLAG_READY);
	return SWITCH_STATUS_SUCCESS;
}

static switch_status_t sherpa_asr_resume(switch_asr_handle_t *ah)
{
	sherpa_t *so = (sherpa_t *) ah->private_info;

	switch_mutex_lock(so->mutex);
	start_utterance(so);
	switch_mutex_unlock(so->mutex);
	return SWITCH_STATUS_SUCCESS;
}

static switch_status_t sherpa_asr_check_results(switch_asr_handle_t *ah, switch_asr_flag_t *flags)
{
	sherpa_t *so = (sherpa_t *) ah->private_info;

	return (so->ev_head || switch_test_flag(so, SOFLAG_NOINPUT) || switch_test_flag(so, SOFLAG_OVERLOAD) || switch_test_flag(so, SOFLAG_NOMATCH) ||
			switch_test_flag(so, SOFLAG_HAS_TEXT) || switch_test_flag(so, SOFLAG_BARGE)) ? SWITCH_STATUS_SUCCESS : SWITCH_STATUS_FALSE;
}

static switch_status_t sherpa_asr_get_results(switch_asr_handle_t *ah, char **xmlstr, switch_asr_flag_t *flags)
{
	sherpa_t *so = (sherpa_t *) ah->private_info;
	switch_status_t status = SWITCH_STATUS_SUCCESS;
	const char *gname = switch_str_nil(so->grammar_name);
	so_event_t *e;

	/* continuous mode: one queued event per call, in order */
	if ((e = event_pop(so))) {
		if (e->barge) {
			status = SWITCH_STATUS_BREAK;
		} else {
			*xmlstr = e->xml;
		}
		free(e);
		return status;
	}

	if (switch_test_flag(so, SOFLAG_BARGE)) {
		switch_clear_flag_locked(so, SOFLAG_BARGE);
		status = SWITCH_STATUS_BREAK;
	}

	if (switch_test_flag(so, SOFLAG_HAS_TEXT)) {
		switch_clear_flag_locked(so, SOFLAG_HAS_TEXT);
		*xmlstr = text_xml(so);
	} else if (switch_test_flag(so, SOFLAG_NOINPUT)) {
		switch_clear_flag_locked(so, SOFLAG_NOINPUT);
		*xmlstr = switch_mprintf("<?xml version=\"1.0\"?>\n"
								 "<result grammar=\"%s\">\n"
								 "  <interpretation>\n"
								 "    <input mode=\"speech\"><noinput/></input>\n"
								 "  </interpretation>\n"
								 "</result>\n", gname);
	} else if (switch_test_flag(so, SOFLAG_OVERLOAD)) {
		switch_clear_flag_locked(so, SOFLAG_OVERLOAD);
		*xmlstr = overload_xml(so);
	} else if (switch_test_flag(so, SOFLAG_NOMATCH)) {
		switch_clear_flag_locked(so, SOFLAG_NOMATCH);
		*xmlstr = nomatch_xml(so);
	}

	return status;
}

static switch_status_t sherpa_asr_start_input_timers(switch_asr_handle_t *ah)
{
	sherpa_t *so = (sherpa_t *) ah->private_info;

	switch_mutex_lock(so->flag_mutex);
	if (!switch_test_flag(so, SOFLAG_SPEECH)) {
		switch_set_flag(so, SOFLAG_INPUT_TIMERS);
		so->timers_start = switch_micro_time_now();
	}
	switch_mutex_unlock(so->flag_mutex);
	return SWITCH_STATUS_SUCCESS;
}

static void sherpa_asr_text_param(switch_asr_handle_t *ah, char *param, const char *val)
{
	sherpa_t *so = (sherpa_t *) ah->private_info;

	if (zstr(param) || zstr(val)) return;

	if (!strcasecmp(param, "no-input-timeout") && switch_is_number(val)) {
		so->no_input_timeout = atoi(val);
	} else if (!strcasecmp(param, "speech-timeout") && switch_is_number(val)) {
		so->speech_timeout = atoi(val);
	} else if (!strcasecmp(param, "start-input-timers")) {
		so->start_input_timers = switch_true(val);
	} else if (!strcasecmp(param, "energy-threshold") && switch_is_number(val)) {
		so->energy_threshold = atoi(val);
	} else if (!strcasecmp(param, "min-voiced-ms") && switch_is_number(val)) {
		so->min_voiced_ms = atoi(val);
	} else if (!strcasecmp(param, "skip-silence")) {
		so->skip_silence = switch_true(val);
	} else if (!strcasecmp(param, "silence-preroll-ms") && switch_is_number(val)) {
		so->preroll_ms = atoi(val);
	} else if (!strcasecmp(param, "silence-hangover-ms") && switch_is_number(val)) {
		so->hangover_ms = atoi(val);
	} else if (!strcasecmp(param, "auto-resume")) {
		if (switch_true(val)) switch_set_flag(ah, SWITCH_ASR_FLAG_AUTO_RESUME); else switch_clear_flag(ah, SWITCH_ASR_FLAG_AUTO_RESUME);
	} else if (!strcasecmp(param, "match-threshold")) {
		so->match_threshold = (float) atof(val);
	} else {
		return;
	}
	switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_DEBUG, "sherpa_onnx: %s = %s\n", param, val);
}

static void sherpa_asr_numeric_param(switch_asr_handle_t *ah, char *param, int val)
{
	char *s = switch_mprintf("%d", val);
	sherpa_asr_text_param(ah, param, s);
	switch_safe_free(s);
}

static void sherpa_asr_float_param(switch_asr_handle_t *ah, char *param, double val)
{
	char *s = switch_mprintf("%f", val);
	sherpa_asr_text_param(ah, param, s);
	switch_safe_free(s);
}

/* ------------------------------------------------------------ module */

static char *resolve_path(const char *val)
{
	if (zstr(val)) return NULL;
	if (switch_is_file_path(val)) return switch_core_strdup(globals.pool, val);
	return switch_core_sprintf(globals.pool, "%s%s%s", globals.grammar_dir, SWITCH_PATH_SEPARATOR, val);
}

static switch_status_t load_config(void)
{
	const char *cf = "sherpa_onnx.conf";
	switch_xml_t cfg, xml, settings, param;

	globals.grammar_dir = SWITCH_GLOBAL_dirs.grammar_dir;
	globals.provider = "cpu";
	globals.decoding_method = "modified_beam_search";
	globals.num_threads = 1;
	globals.feature_sample_rate = 16000;
	globals.feature_dim = 80;
	globals.max_active_paths = 4;
	globals.rule1_min_trailing_silence = 2.4f;
	globals.rule2_min_trailing_silence = 0.8f;
	globals.rule3_min_utterance_length = 20.0f;
	globals.hotwords_score = 1.5f;
	globals.match_threshold = 0.75f;
	globals.no_input_timeout = 5000;
	globals.speech_timeout = 15000;
	globals.energy_threshold = 200;
	globals.min_voiced_ms = 100;
	globals.skip_silence = 0;
	globals.silence_preroll_ms = 300;
	globals.silence_hangover_ms = 1000;
	globals.max_backlog_ms = 60000;
	globals.max_listen_ms = 0;
	globals.max_sessions = 0;
	globals.decode_nice = -10;
	globals.core_resample = 0;  /* FS core (speex) 8k->16k measurably hurt accuracy vs sherpa's resampler */

	if (!(xml = switch_xml_open_cfg(cf, &cfg, NULL))) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "Open of %s failed\n", cf);
		return SWITCH_STATUS_TERM;
	}

	/* grammar-dir first: relative model paths resolve against it */
	if ((settings = switch_xml_child(cfg, "settings"))) {
		for (param = switch_xml_child(settings, "param"); param; param = param->next) {
			if (!strcasecmp(switch_xml_attr_soft(param, "name"), "grammar-dir") && !zstr(switch_xml_attr_soft(param, "value"))) {
				globals.grammar_dir = switch_core_strdup(globals.pool, switch_xml_attr_soft(param, "value"));
			}
		}
		for (param = switch_xml_child(settings, "param"); param; param = param->next) {
			const char *var = switch_xml_attr_soft(param, "name");
			const char *val = switch_xml_attr_soft(param, "value");

			if (zstr(val)) continue;
			if (!strcasecmp(var, "encoder")) globals.encoder = resolve_path(val);
			else if (!strcasecmp(var, "decoder")) globals.decoder = resolve_path(val);
			else if (!strcasecmp(var, "joiner")) globals.joiner = resolve_path(val);
			else if (!strcasecmp(var, "tokens")) globals.tokens = resolve_path(val);
			else if (!strcasecmp(var, "provider")) globals.provider = switch_core_strdup(globals.pool, val);
			else if (!strcasecmp(var, "modeling-unit")) globals.modeling_unit = switch_core_strdup(globals.pool, val);
			else if (!strcasecmp(var, "bpe-vocab")) globals.bpe_vocab = resolve_path(val);
			else if (!strcasecmp(var, "decoding-method")) globals.decoding_method = switch_core_strdup(globals.pool, val);
			else if (!strcasecmp(var, "num-threads")) globals.num_threads = atoi(val);
			else if (!strcasecmp(var, "feature-sample-rate")) globals.feature_sample_rate = atoi(val);
			else if (!strcasecmp(var, "feature-dim")) globals.feature_dim = atoi(val);
			else if (!strcasecmp(var, "max-active-paths")) globals.max_active_paths = atoi(val);
			else if (!strcasecmp(var, "debug")) globals.debug = switch_true(val);
			else if (!strcasecmp(var, "rule1-min-trailing-silence")) globals.rule1_min_trailing_silence = (float) atof(val);
			else if (!strcasecmp(var, "rule2-min-trailing-silence")) globals.rule2_min_trailing_silence = (float) atof(val);
			else if (!strcasecmp(var, "rule3-min-utterance-length")) globals.rule3_min_utterance_length = (float) atof(val);
			else if (!strcasecmp(var, "hotwords-score")) globals.hotwords_score = (float) atof(val);
			else if (!strcasecmp(var, "hotwords-uppercase")) globals.hotwords_uppercase = switch_true(val);
			else if (!strcasecmp(var, "match-threshold")) globals.match_threshold = (float) atof(val);
			else if (!strcasecmp(var, "no-input-timeout")) globals.no_input_timeout = atoi(val);
			else if (!strcasecmp(var, "speech-timeout")) globals.speech_timeout = atoi(val);
			else if (!strcasecmp(var, "start-input-timers")) globals.start_input_timers = switch_true(val);
			else if (!strcasecmp(var, "auto-resume")) globals.auto_resume = switch_true(val);
			else if (!strcasecmp(var, "energy-threshold")) globals.energy_threshold = atoi(val);
			else if (!strcasecmp(var, "min-voiced-ms")) globals.min_voiced_ms = atoi(val);
			else if (!strcasecmp(var, "skip-silence")) globals.skip_silence = switch_true(val);
			else if (!strcasecmp(var, "silence-preroll-ms")) globals.silence_preroll_ms = atoi(val);
			else if (!strcasecmp(var, "silence-hangover-ms")) globals.silence_hangover_ms = atoi(val);
			else if (!strcasecmp(var, "max-backlog-ms")) globals.max_backlog_ms = atoi(val);
			else if (!strcasecmp(var, "max-listen-ms")) globals.max_listen_ms = atoi(val);
			else if (!strcasecmp(var, "max-sessions")) globals.max_sessions = atoi(val);
			else if (!strcasecmp(var, "decode-nice")) globals.decode_nice = atoi(val);
			else if (!strcasecmp(var, "core-resample")) globals.core_resample = switch_true(val);
			else if (!strcasecmp(var, "serialize-decode")) globals.serialize_decode = switch_true(val);
		}
	}
	switch_xml_free(xml);

	if (zstr(globals.encoder) || zstr(globals.decoder) || zstr(globals.joiner) || zstr(globals.tokens)) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "sherpa_onnx: encoder, decoder, joiner and tokens are required\n");
		return SWITCH_STATUS_TERM;
	}
	return SWITCH_STATUS_SUCCESS;
}

static int check_file(const char *what, const char *path)
{
	if (zstr(path) || switch_file_exists(path, globals.pool) != SWITCH_STATUS_SUCCESS) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "sherpa_onnx: %s file not found: %s\n", what, switch_str_nil(path));
		return 0;
	}
	return 1;
}

/* sherpa-onnx validates its config inside CreateOnlineRecognizer and calls
 * exit() on failure, which would take down the whole FreeSWITCH process.
 * Reject anything it would reject before handing it over. */
static switch_status_t validate_config(void)
{
	int ok = 1;

	ok &= check_file("encoder", globals.encoder);
	ok &= check_file("decoder", globals.decoder);
	ok &= check_file("joiner", globals.joiner);
	ok &= check_file("tokens", globals.tokens);

	if (strcmp(globals.decoding_method, "greedy_search") && strcmp(globals.decoding_method, "modified_beam_search")) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "sherpa_onnx: decoding-method must be greedy_search or modified_beam_search, got '%s'\n",
						  globals.decoding_method);
		ok = 0;
	}
	if (!zstr(globals.modeling_unit)) {
		if (strcmp(globals.modeling_unit, "cjkchar") && strcmp(globals.modeling_unit, "bpe") && strcmp(globals.modeling_unit, "cjkchar+bpe")) {
			switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "sherpa_onnx: modeling-unit must be cjkchar, bpe or cjkchar+bpe, got '%s'\n",
							  globals.modeling_unit);
			ok = 0;
		} else if (strstr(globals.modeling_unit, "bpe")) {
			ok &= check_file("bpe-vocab", globals.bpe_vocab);
		}
	}
	if (globals.max_sessions < 0 || globals.decode_nice < -20 || globals.decode_nice > 19) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "sherpa_onnx: max-sessions must be >= 0 and decode-nice within -20..19\n");
		return SWITCH_STATUS_FALSE;
	}
	if (globals.num_threads < 1 || globals.feature_dim < 1 || globals.feature_sample_rate < 1 || globals.max_active_paths < 1) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "sherpa_onnx: num-threads, feature-dim, feature-sample-rate and max-active-paths must be > 0\n");
		ok = 0;
	}
	return ok ? SWITCH_STATUS_SUCCESS : SWITCH_STATUS_FALSE;
}

static switch_status_t create_recognizer(void)
{
	SherpaOnnxOnlineRecognizerConfig c;

	if (validate_config() != SWITCH_STATUS_SUCCESS) {
		return SWITCH_STATUS_FALSE;
	}

	/* zero-init so fields added by newer sherpa-onnx releases get defaults */
	memset(&c, 0, sizeof(c));
	c.feat_config.sample_rate = globals.feature_sample_rate;
	c.feat_config.feature_dim = globals.feature_dim;
	c.model_config.transducer.encoder = globals.encoder;
	c.model_config.transducer.decoder = globals.decoder;
	c.model_config.transducer.joiner = globals.joiner;
	c.model_config.tokens = globals.tokens;
	c.model_config.num_threads = globals.num_threads;
	c.model_config.provider = globals.provider;
	c.model_config.debug = globals.debug;
	c.model_config.modeling_unit = globals.modeling_unit;
	c.model_config.bpe_vocab = globals.bpe_vocab;
	c.decoding_method = globals.decoding_method;
	c.max_active_paths = globals.max_active_paths;
	c.enable_endpoint = 1;
	c.rule1_min_trailing_silence = globals.rule1_min_trailing_silence;
	c.rule2_min_trailing_silence = globals.rule2_min_trailing_silence;
	c.rule3_min_utterance_length = globals.rule3_min_utterance_length;
	c.hotwords_score = globals.hotwords_score;

	if (!(globals.recognizer = SherpaOnnxCreateOnlineRecognizer(&c))) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "sherpa_onnx: failed to create recognizer (encoder=%s)\n", globals.encoder);
		return SWITCH_STATUS_FALSE;
	}
	switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_INFO, "sherpa_onnx: recognizer ready (encoder=%s, decoding=%s, threads=%d, provider=%s)\n",
					  globals.encoder, globals.decoding_method, globals.num_threads, globals.provider);
	return SWITCH_STATUS_SUCCESS;
}

SWITCH_MODULE_LOAD_FUNCTION(mod_sherpa_onnx_load)
{
	switch_asr_interface_t *asr_interface;

	memset(&globals, 0, sizeof(globals));
	globals.pool = pool;
	switch_mutex_init(&globals.decode_mutex, SWITCH_MUTEX_NESTED, pool);
	switch_mutex_init(&globals.sessions_mutex, SWITCH_MUTEX_NESTED, pool);

	if (load_config() != SWITCH_STATUS_SUCCESS || create_recognizer() != SWITCH_STATUS_SUCCESS) {
		return SWITCH_STATUS_FALSE;
	}

	*module_interface = switch_loadable_module_create_module_interface(pool, modname);

	asr_interface = switch_loadable_module_create_interface(*module_interface, SWITCH_ASR_INTERFACE);
	asr_interface->interface_name = "sherpa_onnx";
	asr_interface->asr_open = sherpa_asr_open;
	asr_interface->asr_load_grammar = sherpa_asr_load_grammar;
	asr_interface->asr_unload_grammar = sherpa_asr_unload_grammar;
	asr_interface->asr_close = sherpa_asr_close;
	asr_interface->asr_feed = sherpa_asr_feed;
	asr_interface->asr_resume = sherpa_asr_resume;
	asr_interface->asr_pause = sherpa_asr_pause;
	asr_interface->asr_check_results = sherpa_asr_check_results;
	asr_interface->asr_get_results = sherpa_asr_get_results;
	asr_interface->asr_start_input_timers = sherpa_asr_start_input_timers;
	asr_interface->asr_text_param = sherpa_asr_text_param;
	asr_interface->asr_numeric_param = sherpa_asr_numeric_param;
	asr_interface->asr_float_param = sherpa_asr_float_param;

	return SWITCH_STATUS_SUCCESS;
}

SWITCH_MODULE_SHUTDOWN_FUNCTION(mod_sherpa_onnx_shutdown)
{
	if (globals.recognizer) {
		SherpaOnnxDestroyOnlineRecognizer(globals.recognizer);
		globals.recognizer = NULL;
	}
	return SWITCH_STATUS_UNLOAD;
}

/* For Emacs:
 * Local Variables:
 * mode:c
 * indent-tabs-mode:t
 * tab-width:4
 * c-basic-offset:4
 * End:
 * For VIM:
 * vim:set softtabstop=4 shiftwidth=4 tabstop=4 noet:
 */
