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
 *  - Audio is decoded inline in asr_feed (media-bug read thread), the same
 *    way mod_pocketsphinx does it. TODO: move decode to a worker pool if
 *    per-chunk decode time shows up as read-path jitter.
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

SWITCH_MODULE_LOAD_FUNCTION(mod_sherpa_onnx_load);
SWITCH_MODULE_SHUTDOWN_FUNCTION(mod_sherpa_onnx_shutdown);
SWITCH_MODULE_DEFINITION(mod_sherpa_onnx, mod_sherpa_onnx_load, mod_sherpa_onnx_shutdown, NULL);

#define DICTATION_GRAMMAR "builtin:dictation"

static struct {
	switch_memory_pool_t *pool;
	const SherpaOnnxOnlineRecognizer *recognizer;
	switch_mutex_t *decode_mutex;   /* only used when serialize_decode */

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
	SOFLAG_BARGE        = (1 << 6)
} so_flag_t;

typedef struct {
	char *phrase;   /* as written in the grammar */
	char *tag;      /* semantic value, may be NULL */
	char **words;   /* normalized words */
	int nwords;
} so_phrase_t;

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
} sherpa_t;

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
	if (so->stream) SherpaOnnxOnlineStreamReset(globals.recognizer, so->stream);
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

/* Map a final transcript onto the grammar. Sets HAS_TEXT or NOMATCH. */
static void finalize_result(sherpa_t *so, const char *text)
{
	char *norm = normalize_text(so->pool, text);
	char **hw;
	int nhw = split_words(so->pool, norm, &hw);
	int i, best = -1;
	float best_score = -1.0f;

	so->hyp = switch_core_strdup(so->pool, text);
	so->utt_end = so->samples;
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

	switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_DEBUG, "sherpa_onnx: hyp='%s' matched='%s' tag='%s' score=%d best='%s' best_score=%.2f threshold=%.2f\n",
					  so->hyp, switch_str_nil(so->matched), switch_str_nil(so->tag), so->confidence,
					  best >= 0 ? so->phrases[best].phrase : "", best_score, so->match_threshold);

	switch_mutex_lock(so->flag_mutex);
	switch_clear_flag(so, SOFLAG_READY | SOFLAG_INPUT_TIMERS);
	switch_set_flag(so, so->matched ? SOFLAG_HAS_TEXT : SOFLAG_NOMATCH);
	switch_mutex_unlock(so->flag_mutex);
}

/* ------------------------------------------------------------ ASR interface */

static switch_status_t sherpa_asr_open(switch_asr_handle_t *ah, const char *codec, int rate, const char *dest, switch_asr_flag_t *flags)
{
	sherpa_t *so;

	if (!(so = switch_core_alloc(ah->memory_pool, sizeof(*so)))) {
		return SWITCH_STATUS_MEMERR;
	}
	so->pool = ah->memory_pool;
	switch_mutex_init(&so->flag_mutex, SWITCH_MUTEX_NESTED, ah->memory_pool);
	switch_mutex_init(&so->mutex, SWITCH_MUTEX_NESTED, ah->memory_pool);
	ah->private_info = so;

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

	switch_mutex_lock(so->mutex);
	stream_recreate(so);
	switch_mutex_unlock(so->mutex);

	if (!so->stream) {
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "sherpa_onnx: failed to create stream\n");
		return SWITCH_STATUS_FALSE;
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

	switch_mutex_lock(so->mutex);
	if (so->stream) {
		SherpaOnnxDestroyOnlineStream(so->stream);
		so->stream = NULL;
	}
	switch_safe_free(so->fbuf);
	so->fbuf_len = 0;
	switch_mutex_unlock(so->mutex);

	switch_clear_flag_locked(so, SOFLAG_READY);
	switch_set_flag(ah, SWITCH_ASR_FLAG_CLOSED);
	return SWITCH_STATUS_SUCCESS;
}

static switch_status_t sherpa_asr_feed(switch_asr_handle_t *ah, void *data, unsigned int len, switch_asr_flag_t *flags)
{
	sherpa_t *so = (sherpa_t *) ah->private_info;
	const int16_t *pcm = (const int16_t *) data;
	size_t i, n = len / sizeof(int16_t);
	const SherpaOnnxOnlineRecognizerResult *r;
	switch_time_t now;
	int endpoint;

	if (switch_test_flag(ah, SWITCH_ASR_FLAG_CLOSED)) return SWITCH_STATUS_BREAK;
	so->samples += n;
	if (!switch_test_flag(so, SOFLAG_READY) || !n) return SWITCH_STATUS_SUCCESS;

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
		if (sqrt(sumsq / n) >= so->energy_threshold) {
			so->voiced_ms += (int) (n * 1000 / so->rate);
		}
	}

	SherpaOnnxOnlineStreamAcceptWaveform(so->stream, so->rate, so->fbuf, (int32_t) n);
	decode_ready(so);

	now = switch_micro_time_now();
	r = SherpaOnnxGetOnlineStreamResult(globals.recognizer, so->stream);

	if (r && !zstr(r->text) && !switch_test_flag(so, SOFLAG_SPEECH) && so->voiced_ms == 0) {
		/* text out of line noise / comfort noise: the model hallucinated, drop it */
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_DEBUG, "sherpa_onnx: discarding '%s' (no voiced audio)\n", r->text);
		SherpaOnnxOnlineStreamReset(globals.recognizer, so->stream);
		SherpaOnnxDestroyOnlineRecognizerResult(r);
		r = NULL;
	}

	if (r && !zstr(r->text) && !switch_test_flag(so, SOFLAG_SPEECH) && so->voiced_ms >= so->min_voiced_ms) {
		/* first words: stop no-input timer and signal barge-in */
		switch_mutex_lock(so->flag_mutex);
		switch_set_flag(so, SOFLAG_SPEECH | SOFLAG_BARGE);
		switch_clear_flag(so, SOFLAG_INPUT_TIMERS);
		switch_mutex_unlock(so->flag_mutex);
		so->speech_start = now;
		so->utt_start = so->samples;
		switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_DEBUG, "sherpa_onnx: speech start '%s'\n", r->text);
	}

	endpoint = SherpaOnnxOnlineStreamIsEndpoint(globals.recognizer, so->stream);

	if (switch_test_flag(so, SOFLAG_SPEECH)) {
		int max_speech = so->speech_timeout > 0 && (now - so->speech_start) / 1000 >= so->speech_timeout;
		if (endpoint || max_speech) {
			if (max_speech && !endpoint) {
				/* flush whatever is left in the model's lookahead */
				SherpaOnnxOnlineStreamInputFinished(so->stream);
				decode_ready(so);
				if (r) SherpaOnnxDestroyOnlineRecognizerResult(r);
				r = SherpaOnnxGetOnlineStreamResult(globals.recognizer, so->stream);
			}
			finalize_result(so, r && r->text ? r->text : "");
		}
	} else {
		if (endpoint) {
			/* rule1 fired on leading silence: keep listening on a clean state */
			switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_DEBUG, "sherpa_onnx: endpoint before speech (text='%s' voiced=%dms), resetting stream\n",
							  r && r->text ? r->text : "", so->voiced_ms);
			SherpaOnnxOnlineStreamReset(globals.recognizer, so->stream);
			so->voiced_ms = 0;
		}
		if (switch_test_flag(so, SOFLAG_INPUT_TIMERS) && so->no_input_timeout > 0 &&
			(now - so->timers_start) / 1000 >= so->no_input_timeout) {
			switch_mutex_lock(so->flag_mutex);
			switch_clear_flag(so, SOFLAG_READY | SOFLAG_INPUT_TIMERS);
			switch_set_flag(so, SOFLAG_NOINPUT);
			switch_mutex_unlock(so->flag_mutex);
		}
	}

	if (r) SherpaOnnxDestroyOnlineRecognizerResult(r);

end:
	switch_mutex_unlock(so->mutex);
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

	return (switch_test_flag(so, SOFLAG_NOINPUT) || switch_test_flag(so, SOFLAG_NOMATCH) ||
			switch_test_flag(so, SOFLAG_HAS_TEXT) || switch_test_flag(so, SOFLAG_BARGE)) ? SWITCH_STATUS_SUCCESS : SWITCH_STATUS_FALSE;
}

static switch_status_t sherpa_asr_get_results(switch_asr_handle_t *ah, char **xmlstr, switch_asr_flag_t *flags)
{
	sherpa_t *so = (sherpa_t *) ah->private_info;
	switch_status_t status = SWITCH_STATUS_SUCCESS;
	const char *gname = switch_str_nil(so->grammar_name);

	if (switch_test_flag(so, SOFLAG_BARGE)) {
		switch_clear_flag_locked(so, SOFLAG_BARGE);
		status = SWITCH_STATUS_BREAK;
	}

	if (switch_test_flag(so, SOFLAG_HAS_TEXT)) {
		char *input = xml_escape(so->matched);
		char *instance = xml_escape(so->tag ? so->tag : so->matched);
		char *raw = xml_escape(so->hyp);

		switch_clear_flag_locked(so, SOFLAG_HAS_TEXT);
		*xmlstr = switch_mprintf("<?xml version=\"1.0\"?>\n"
								 "<result grammar=\"%s\">\n"
								 "  <interpretation grammar=\"%s\" confidence=\"%d\" start-ms=\"%llu\" end-ms=\"%llu\">\n"
								 "    <instance>%s</instance>\n"
								 "    <input mode=\"speech\">%s</input>\n"
								 "    <raw>%s</raw>\n"
								 "  </interpretation>\n"
								 "</result>\n", gname, gname, so->confidence, (unsigned long long) (so->utt_start * 1000 / so->rate), (unsigned long long) (so->utt_end * 1000 / so->rate), instance, input, raw);
		switch_safe_free(input);
		switch_safe_free(instance);
		switch_safe_free(raw);

		if (switch_test_flag(ah, SWITCH_ASR_FLAG_AUTO_RESUME)) {
			switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_DEBUG, "sherpa_onnx: auto resuming\n");
			sherpa_asr_resume(ah);
		}
	} else if (switch_test_flag(so, SOFLAG_NOINPUT)) {
		switch_clear_flag_locked(so, SOFLAG_NOINPUT);
		*xmlstr = switch_mprintf("<?xml version=\"1.0\"?>\n"
								 "<result grammar=\"%s\">\n"
								 "  <interpretation>\n"
								 "    <input mode=\"speech\"><noinput/></input>\n"
								 "  </interpretation>\n"
								 "</result>\n", gname);
	} else if (switch_test_flag(so, SOFLAG_NOMATCH)) {
		char *raw = xml_escape(so->hyp);

		switch_clear_flag_locked(so, SOFLAG_NOMATCH);
		*xmlstr = switch_mprintf("<?xml version=\"1.0\"?>\n"
								 "<result grammar=\"%s\">\n"
								 "  <interpretation>\n"
								 "    <input mode=\"speech\"><nomatch/></input>\n"
								 "    <raw>%s</raw>\n"
								 "  </interpretation>\n"
								 "</result>\n", gname, raw);
		switch_safe_free(raw);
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
