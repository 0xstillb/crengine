// thaibreak.cpp — Thai word-segmentation for crengine, Deepcut primary +
//                  libthai fallback.
//
// Thai has no inter-word spaces; Unicode Standard Annex #14 classifies every
// Thai codepoint as class SA ("complex, externally resolved") so libunibreak
// alone will either refuse every break inside a Thai run or break at every
// char — both wrong for a reader.
//
// This file plugs a dictionary/neural word-break post-pass in after
// lvtextfm's libunibreak loop: for each Thai span the layout engine hands
// us, we OR `LCHAR_ALLOW_WRAP_AFTER` onto positions reported as word
// boundaries.
//
// Two engines live here:
//
//   1. PRIMARY — Deepcut (https://github.com/rkcosmos/deepcut). A small
//      CNN (~535k params) trained on BEST2010 that scores ~98% F1 on
//      modern Thai text, closing the gap on proper names, loanwords,
//      slang and compound words that a dictionary-only segmenter misses.
//      We ship the Keras model exported to ONNX and run it via ONNX
//      Runtime Mobile at inference time.
//
//   2. FALLBACK — libthai's `th_brk_find_breaks()`. Dictionary-based,
//      ~85% F1, tiny (~580 KB dict). Kept live so that if the ORT session
//      fails to init (missing .so, missing model file, unsupported op)
//      Thai still word-breaks, just less smartly. Zero cost to keep
//      because libthai is already linked anyway for the dictionary asset.
//
// The external hook signature — `void thai_dict_break(const lChar32*, int,
// lUInt16*)` — is unchanged from the libthai-only fork, so textlang.cpp,
// lvtextfm.cpp and the Lua/FFI surface stay byte-identical.
//
// Thai fork — see base/thirdparty/onnxruntime/ for the ORT build,
// base/thirdparty/libthai/ for libthai, data/thai/deepcut.onnx for the
// CNN weights.

#include "../include/lvtypes.h"
#include "../include/lvfnt.h"    // for LCHAR_ALLOW_WRAP_AFTER

#include <thai/thbrk.h>
#include <thai/thctype.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(USE_ONNXRUNTIME)
#include "deepcut_maps.h"
#include <array>
#include <dlfcn.h>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#endif

namespace {

#if defined(USE_ONNXRUNTIME)
// ---------------------------------------------------------------------------
// Deepcut character-id / type-id lookup (binary search on sorted tables
// defined in deepcut_maps.h). Out-of-vocab codepoints collapse to the
// "other"/"o" defaults, which is also what Deepcut's Python training path
// does via `df['char'].map(CHARS_MAP).fillna(CHARS_MAP['other'])`.
// ---------------------------------------------------------------------------

static inline int deepcut_lookup(const DeepcutMapEntry * tbl, int n,
                                 uint32_t cp, int def) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        uint32_t k = tbl[mid].cp;
        if (k == cp) return tbl[mid].id;
        if (k < cp)  lo = mid + 1;
        else         hi = mid - 1;
    }
    return def;
}

static inline int deepcut_char_id(uint32_t cp) {
    return deepcut_lookup(DEEPCUT_CHAR_MAP, DEEPCUT_CHAR_MAP_LEN, cp,
                          DEEPCUT_CHAR_DEFAULT);
}

static inline int deepcut_type_id(uint32_t cp) {
    return deepcut_lookup(DEEPCUT_TYPE_MAP, DEEPCUT_TYPE_MAP_LEN, cp,
                          DEEPCUT_TYPE_DEFAULT);
}

// ---------------------------------------------------------------------------
// ORT session (singleton, lazy, leaked for process lifetime — same pattern
// as the libthai handle below). If init fails the session stays null and
// every call falls through to libthai.
// ---------------------------------------------------------------------------

static Ort::Env *     g_ort_env     = NULL;
static Ort::Session * g_ort_session = NULL;
static bool           g_ort_tried   = false;

// Input / output names baked into the ONNX graph by the export step.
// If the model is ever re-exported these may need to change; cross-check
// with `onnx.load(...).graph.{input,output}[i].name`.
static const char * const ORT_INPUT_NAMES[]  = { "char_ids", "type_ids" };
static const char * const ORT_OUTPUT_NAMES[] = { "dense_13" };

static Ort::Session * get_ort_session() {
    if (g_ort_tried) return g_ort_session;
    g_ort_tried = true;

    const char * model_path = getenv("DEEPCUT_MODEL_PATH");
    if (!model_path || !*model_path) return NULL;

    // Keep ONNX Runtime optional at load time so older Android devices
    // can still open books with libthai if the runtime cannot be loaded.
    void * library = dlopen("libonnxruntime.so", RTLD_NOW | RTLD_LOCAL);
    if (!library) return NULL;

    const auto get_api_base = reinterpret_cast<decltype(&OrtGetApiBase)>(
        dlsym(library, "OrtGetApiBase"));
    const OrtApiBase * api_base = get_api_base ? get_api_base() : NULL;
    const OrtApi * api = api_base ? api_base->GetApi(ORT_API_VERSION) : NULL;
    if (!api) {
        dlclose(library);
        return NULL;
    }
    Ort::InitApi(api);

    try {
        g_ort_env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "deepcut");
        Ort::SessionOptions opts;
        // E-ink devices are single-core bound on the UI thread anyway;
        // forcing 1 intra-op thread avoids paying thread-pool init cost
        // for the ~6 ms CNN forward pass.
        opts.SetIntraOpNumThreads(1);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
        g_ort_session = new Ort::Session(*g_ort_env, model_path, opts);
    } catch (...) {
        delete g_ort_env;
        g_ort_env = NULL;
        Ort::InitApi(NULL);
        dlclose(library);
    }
    return g_ort_session;
}
#endif

// ---------------------------------------------------------------------------
// libthai fallback — body preserved verbatim from the libthai-only fork,
// renamed so it can be called from the unified `thai_dict_break()` entry.
// ---------------------------------------------------------------------------

static ThBrk * g_thbrk       = NULL;
static bool    g_thbrk_tried = false;

static ThBrk * get_thbrk() {
    if (g_thbrk_tried) return g_thbrk;
    g_thbrk_tried = true;
    // th_brk_new(NULL) uses the dictionary search path compiled into
    // libthai plus the LIBTHAI_DICTDIR env var (set by credocument.lua
    // before crengine loads).
    g_thbrk = th_brk_new(NULL);
    return g_thbrk;
}

// Thai block (U+0E01..U+0E5B) maps 1:1 to TIS-620 (0xA1..0xFB). Everything
// else collapses to '?' — libthai treats it as a word separator, and since
// we only consume returned positions (never the transformed text) the
// separator byte doesn't matter.
static inline unsigned char utf32_to_tis620(lChar32 c) {
    if (c >= 0x0E01 && c <= 0x0E5B) return (unsigned char)(c - 0x0E01 + 0xA1);
    if (c < 0x80)                   return (unsigned char)c;
    return '?';
}

static void thai_dict_break_libthai(const lChar32 * text, int len,
                                    lUInt16 * flags) {
    ThBrk * brk = get_thbrk();
    if (!brk) return;  // no dict → silent no-op (same as upstream crengine)

    // Most Thai pages fit in <4 KB; fall back to malloc for larger spans.
    const int stack_cap = 4096;
    unsigned char stack_buf[stack_cap];
    unsigned char * tis = stack_buf;
    if (len + 1 > stack_cap) {
        tis = (unsigned char *)malloc((size_t)len + 1);
        if (!tis) return;
    }
    for (int i = 0; i < len; i++) tis[i] = utf32_to_tis620(text[i]);
    tis[len] = 0;

    int * positions = (int *)malloc(sizeof(int) * (size_t)len);
    if (!positions) { if (tis != stack_buf) free(tis); return; }

    int nfound = th_brk_find_breaks(brk, (const thchar_t *)tis, positions, len);
    for (int i = 0; i < nfound; i++) {
        int p = positions[i];
        // libthai uses "1-based past-word" convention: pos=3 means a break
        // before tis[3], i.e. allowed to wrap *after* tis[2].
        if (p >= 1 && p <= len) flags[p - 1] |= LCHAR_ALLOW_WRAP_AFTER;
    }

    free(positions);
    if (tis != stack_buf) free(tis);
}

// ---------------------------------------------------------------------------
#if defined(USE_ONNXRUNTIME)
// Deepcut primary path.
//
// Feature tensor shape: (len, 21) float32 — one 21-element sliding window
// per input position, in Deepcut's native column order:
//
//   cols  0..9   =  text[i+1..i+10]       (future context, near → far)
//   cols 10..19  =  text[i-1..i-10]       (past context,   near → far)
//   col   20     =  text[i]               (current char)
//
// Out-of-bounds positions use DEEPCUT_{CHAR,TYPE}_DEFAULT, matching
// Deepcut's `df.shift().fillna('').map(MAP).fillna(DEFAULT)` pipeline.
//
// Model output "dense_13" is shape (len, 1) — sigmoid probability that
// position i is the *start* of a new word. Decoding matches Python's
// `word_end = (y>0.5)[1:] + [1]` — shift left by 1, last char always a
// word-end. `word_end[i] == true` means we can break *after* index i →
// `flags[i] |= LCHAR_ALLOW_WRAP_AFTER`.
// ---------------------------------------------------------------------------

static void deepcut_build_features(const lChar32 * text, int len,
                                   std::vector<float> & char_feat,
                                   std::vector<float> & type_feat) {
    const int W = DEEPCUT_N_PAD;        // 21
    const int H = DEEPCUT_N_PAD_HALF;   // 10
    // Pre-fill with defaults so out-of-bounds slots don't need per-cell
    // branches in the inner loops.
    char_feat.assign((size_t)len * W, (float)DEEPCUT_CHAR_DEFAULT);
    type_feat.assign((size_t)len * W, (float)DEEPCUT_TYPE_DEFAULT);

    for (int i = 0; i < len; i++) {
        float * c_row = &char_feat[(size_t)i * W];
        float * t_row = &type_feat[(size_t)i * W];

        // +1..+10 into columns 0..9
        int kmax = len - i - 1;
        if (kmax > H) kmax = H;
        for (int k = 1; k <= kmax; k++) {
            uint32_t cp = (uint32_t)text[i + k];
            c_row[k - 1]     = (float)deepcut_char_id(cp);
            t_row[k - 1]     = (float)deepcut_type_id(cp);
        }
        // -1..-10 into columns 10..19
        kmax = i;
        if (kmax > H) kmax = H;
        for (int k = 1; k <= kmax; k++) {
            uint32_t cp = (uint32_t)text[i - k];
            c_row[H + k - 1] = (float)deepcut_char_id(cp);
            t_row[H + k - 1] = (float)deepcut_type_id(cp);
        }
        // 0 → column 20
        uint32_t cp0 = (uint32_t)text[i];
        c_row[W - 1] = (float)deepcut_char_id(cp0);
        t_row[W - 1] = (float)deepcut_type_id(cp0);
    }
}

// Returns true if Deepcut ran and set flags. Returns false on any ORT
// error, in which case the caller falls back to libthai.
static bool thai_dict_break_deepcut(const lChar32 * text, int len,
                                    lUInt16 * flags) {
    struct CachedBreaks {
        std::u32string text;
        std::vector<uint16_t> boundaries;
    };
    // The model's predictions depend only on the text. Keep a bounded cache
    // across reflows, but still run the flag-sensitive postprocessing below
    // the caller on every layout.
    constexpr size_t max_cached_span = 1024;
    static thread_local std::array<CachedBreaks, 2048> cache;
    const std::u32string_view span(text, len);
    CachedBreaks * entry = span.size() <= max_cached_span
        ? &cache[std::hash<std::u32string_view>{}(span) % cache.size()] : nullptr;
    if (entry && std::u32string_view(entry->text) == span) {
        for (uint16_t i : entry->boundaries)
            flags[i] |= LCHAR_ALLOW_WRAP_AFTER;
        flags[len - 1] |= LCHAR_ALLOW_WRAP_AFTER;
        return true;
    }

    Ort::Session * sess = get_ort_session();
    if (!sess) return false;

    std::vector<float> char_feat, type_feat;
    deepcut_build_features(text, len, char_feat, type_feat);

    const int W = DEEPCUT_N_PAD;
    const int64_t shape[2] = { (int64_t)len, (int64_t)W };

    try {
        Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inputs[2] = {
            Ort::Value::CreateTensor<float>(mi,
                char_feat.data(), char_feat.size(), shape, 2),
            Ort::Value::CreateTensor<float>(mi,
                type_feat.data(), type_feat.size(), shape, 2)
        };

        auto outputs = sess->Run(
            Ort::RunOptions{NULL},
            ORT_INPUT_NAMES,  inputs,  2,
            ORT_OUTPUT_NAMES, 1);

        if (outputs.empty() || !outputs[0].IsTensor()) return false;
        const auto output_info = outputs[0].GetTensorTypeAndShapeInfo();
        if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            output_info.GetElementCount() != (size_t)len) return false;
        const float * sig = outputs[0].GetTensorData<float>();

        // Standard Deepcut decoding: `word_end = (y>0.5)[1:] + [1]`.
        std::vector<uint16_t> boundaries;
        for (int i = 0; i < len - 1; i++) {
            if (sig[i + 1] > 0.5f) {
                flags[i] |= LCHAR_ALLOW_WRAP_AFTER;
                if (entry) boundaries.push_back(static_cast<uint16_t>(i));
            }
        }
        flags[len - 1] |= LCHAR_ALLOW_WRAP_AFTER;  // last char always word-end
        if (entry)
            *entry = {std::u32string(span), std::move(boundaries)};
        return true;
    } catch (const Ort::Exception &) {
        return false;
    } catch (...) {
        return false;
    }
}

// ---------------------------------------------------------------------------
// Chinese-Thai surname fix — post-processing whitelist.
// ---------------------------------------------------------------------------
// BEST2010 (the Deepcut training corpus) and libthai's dictionary both have
// essentially zero coverage of `แซ่` + transliterated Chinese clan names.
// The clan names are rare tokens that *happen to contain* common Thai
// sub-words, so the segmenter breaks them into real-looking Thai fragments:
//
//   "แซ่หรวน"    -> "แซ่ห | รวน"     (wrong; "รวน" = "wobble")
//   "แซ่เหลียง"  -> "แซ่เห | ลียง"   (wrong; "เลี้ยง" lives in the dict)
//
// We keep a small whitelist of common clan names and rewrite the flags in
// any matched span: force a break after `แซ่`, clear mid-surname breaks,
// force a break after the surname's last char. Names not in the list are
// untouched — better to leave Deepcut's best-effort than guess blindly.
//
// Table is longest-first so greedy match picks "เหลียง" before "เห".

struct SurnameEntry {
    const char32_t * chars;
    int len;
};
#define SN(s) { (s), (int)(sizeof(s) / sizeof(char32_t)) - 1 }

static const SurnameEntry THAI_CHINESE_SURNAMES[] = {
    // 6 chars
    SN(U"เหลียง"),   // Liang
    // 5 chars
    SN(U"หว่อง"),    SN(U"เหยียน"),   SN(U"เตี่ย"),
    SN(U"หม่อง"),    SN(U"เมิ่ง"),    SN(U"เจียม"),
    // 4 chars
    SN(U"หรวน"),     SN(U"โง้ว"),     SN(U"ก๊วย"),
    SN(U"ฉั่ว"),     SN(U"ตั้ง"),     SN(U"ลิ้ม"),
    SN(U"เตีย"),     SN(U"เจีย"),     SN(U"เจ็ง"),
    SN(U"อึ้ง"),     SN(U"โค้ว"),     SN(U"เซียว"),
    SN(U"จิ้ว"),     SN(U"ซิ้ม"),     SN(U"หม่า"),
    SN(U"หลิน"),     SN(U"หลิว"),     SN(U"หวัง"),
    SN(U"หวู่"),     SN(U"จ่าง"),     SN(U"ฉิ่น"),
    SN(U"ฟุ้ง"),     SN(U"ว่อง"),     SN(U"ว่าน"),
    SN(U"เฮ่า"),
    // 3 chars
    SN(U"เฮง"),      SN(U"แต้"),      SN(U"ม่า"),
    SN(U"ฟู่"),      SN(U"ลี้"),      SN(U"ตัน"),
    SN(U"หลี"),      SN(U"อาว"),      SN(U"เค็ง"),
    SN(U"ซู่"),      SN(U"ชัย"),      SN(U"จาง"),
    SN(U"กัว"),      SN(U"ว่าน"),     SN(U"ขง"),
    SN(U"คัง"),      SN(U"ฮู่"),      SN(U"ซุน"),
    SN(U"เจน"),      SN(U"หย่ง"),
    // 2 chars
    SN(U"ฟู"),       SN(U"ลี"),       SN(U"ลอ"),
    SN(U"กอ"),       SN(U"ซง"),       SN(U"จู"),
};
static const int THAI_CHINESE_SURNAMES_N =
    sizeof(THAI_CHINESE_SURNAMES) / sizeof(THAI_CHINESE_SURNAMES[0]);

// "แซ่" prefix in UTF-32: U+0E41 (แ), U+0E0B (ซ), U+0E48 (่, mai ek)
static const char32_t SAE_PREFIX[3] = { 0x0E41, 0x0E0B, 0x0E48 };

static inline bool surname_matches(const lChar32 * text, int text_len,
                                    int pos, const SurnameEntry & sn) {
    if (pos < 0 || pos + sn.len > text_len) return false;
    for (int k = 0; k < sn.len; k++) {
        if ((char32_t)text[pos + k] != sn.chars[k]) return false;
    }
    return true;
}

static void postprocess_chinese_surnames(const lChar32 * text, int len,
                                         lUInt16 * flags) {
    int i = 0;
    while (i <= len - 4) {  // need at least "แซ่" + 1 surname char
        if ((char32_t)text[i]     != SAE_PREFIX[0] ||
            (char32_t)text[i + 1] != SAE_PREFIX[1] ||
            (char32_t)text[i + 2] != SAE_PREFIX[2]) {
            i++;
            continue;
        }
        // Matched "แซ่" at [i, i+2]. Try whitelist at i+3.
        int surname_pos = i + 3;
        int matched_len = 0;
        for (int k = 0; k < THAI_CHINESE_SURNAMES_N; k++) {
            if (surname_matches(text, len, surname_pos,
                                THAI_CHINESE_SURNAMES[k])) {
                matched_len = THAI_CHINESE_SURNAMES[k].len;
                break;
            }
        }
        if (matched_len == 0) {
            // Unknown clan name — leave the segmenter's decision alone.
            i++;
            continue;
        }
        // Force break AFTER the "่" so "แซ่" and the clan name split cleanly.
        flags[i + 2] |= LCHAR_ALLOW_WRAP_AFTER;
        // Clear any mid-surname breaks (positions i+3 .. end-1 of surname).
        for (int j = i + 3; j < surname_pos + matched_len - 1; j++) {
            flags[j] &= ~LCHAR_ALLOW_WRAP_AFTER;
        }
        // Force break AFTER the last surname char.
        flags[surname_pos + matched_len - 1] |= LCHAR_ALLOW_WRAP_AFTER;
        // Skip past the surname to avoid re-matching.
        i = surname_pos + matched_len;
    }
}

// Some short, common Thai words can still be over-segmented by Deepcut in
// narrow contexts (e.g. "รี|บ"). Keep this list intentionally tiny and only
// glue words we have observed as false-split in reading content.
struct GlueWordEntry {
    const char32_t * chars;
    int len;
};
#define GW(s) { (s), (int)(sizeof(s) / sizeof(char32_t)) - 1 }

static const GlueWordEntry THAI_GLUED_WORDS[] = {
    GW(U"รีบ"),
};
static const int THAI_GLUED_WORDS_N =
    sizeof(THAI_GLUED_WORDS) / sizeof(THAI_GLUED_WORDS[0]);

static inline bool is_thai_cp(lChar32 c) {
    return c >= 0x0E01 && c <= 0x0E5B;
}

static inline bool glue_word_matches(const lChar32 * text, int text_len,
                                     int pos, const GlueWordEntry & gw) {
    if (pos < 0 || pos + gw.len > text_len) return false;
    for (int k = 0; k < gw.len; k++) {
        if ((char32_t)text[pos + k] != gw.chars[k]) return false;
    }
    return true;
}

static void postprocess_known_false_splits(const lChar32 * text, int len,
                                           lUInt16 * flags) {
    int i = 0;
    while (i < len) {
        bool matched = false;
        for (int k = 0; k < THAI_GLUED_WORDS_N; k++) {
            const GlueWordEntry & gw = THAI_GLUED_WORDS[k];
            if (!glue_word_matches(text, len, i, gw))
                continue;
            // Avoid gluing inside a larger Thai token unless we already have
            // a boundary signal on either side.
            bool left_boundary = (i == 0) ||
                !is_thai_cp(text[i - 1]) ||
                ((flags[i - 1] & LCHAR_ALLOW_WRAP_AFTER) != 0);
            bool right_boundary = (i + gw.len >= len) ||
                !is_thai_cp(text[i + gw.len]) ||
                ((flags[i + gw.len - 1] & LCHAR_ALLOW_WRAP_AFTER) != 0);
            if (!left_boundary && !right_boundary)
                continue;

            for (int j = i; j < i + gw.len - 1; j++) {
                flags[j] &= ~LCHAR_ALLOW_WRAP_AFTER;
            }
            flags[i + gw.len - 1] |= LCHAR_ALLOW_WRAP_AFTER;
            i += gw.len;
            matched = true;
            break;
        }
        if (!matched) i++;
    }
}
#endif

} // anonymous namespace

// ===========================================================================
// Public entry point — signature unchanged from the libthai-only fork.
//
//   text:  UTF-32 string of the span (not necessarily NUL-terminated)
//   len:   number of lChar32 elements in text / flags
//   flags: parallel array of LCHAR_* bitflags; we OR in LCHAR_ALLOW_WRAP_AFTER
//          at each word boundary
//
// Fast-paths a span with <2 Thai codepoints (the caller already filters
// by Thai range, but we keep the guard for defensive callers).
// ===========================================================================
extern "C" void thai_dict_break(const lChar32 * text, int len,
                                lUInt16 * flags) {
    if (!text || !flags || len <= 1) return;

    int thai_count = 0;
    for (int i = 0; i < len; i++) {
        if (text[i] >= 0x0E01 && text[i] <= 0x0E5B) {
            if (++thai_count >= 2) break;
        }
    }
    if (thai_count < 2) return;

    // Try the smart segmenter first; on any failure fall through to the
    // dictionary segmenter so Thai still gets word-broken.
#if defined(USE_ONNXRUNTIME)
    if (thai_dict_break_deepcut(text, len, flags)) {
        // Post-process known Chinese-surname failure cases.
        postprocess_chinese_surnames(text, len, flags);
        postprocess_known_false_splits(text, len, flags);
        return;
    }
#endif
    thai_dict_break_libthai(text, len, flags);
}

// Public helper — the Lua/FFI layer calls this at startup (after
// DataStorage:getDataDir() is known) to point libthai at the bundled
// dictionary. Kept for backward compatibility with the libthai-only fork;
// the Deepcut model path is handled separately via DEEPCUT_MODEL_PATH.
extern "C" void thai_set_dict_path(const char * path) {
    if (path && *path) {
#ifdef _WIN32
        _putenv_s("LIBTHAI_DICTDIR", path);
#else
        setenv("LIBTHAI_DICTDIR", path, 1);
#endif
    }
    if (g_thbrk) {
        th_brk_delete(g_thbrk);
        g_thbrk = NULL;
    }
    g_thbrk_tried = false;
}
