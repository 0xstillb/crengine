// thaibreak.cpp — Thai dictionary-based word-break post-pass for crengine.
//
// Thai has no inter-word spaces. Unicode Standard Annex #14 classifies every
// Thai codepoint as class SA ("complex, externally resolved"), so libunibreak
// alone either refuses every break inside a Thai run or breaks at every char
// — both wrong for a reader.
//
// This file plugs libthai's dictionary-based `th_brk_find_breaks()` in as a
// post-pass: after lvtextfm's libunibreak loop has finished for a span,
// lvtextfm calls `thai_dict_break()` on the span's UTF-32 text + m_flags slice,
// and we OR `LCHAR_ALLOW_WRAP_AFTER` onto the positions libthai reports as
// word boundaries.
//
// libthai operates on TIS-620 bytes, not UTF-32, so we convert on the fly.
// The mapping is trivial: every Thai codepoint U+0E01..U+0E5B corresponds 1:1
// to TIS-620 bytes 0xA1..0xFB, and everything else (spaces, punctuation,
// embedded English, control chars) is passed through as its low byte — libthai
// treats non-Thai bytes as word separators, which is exactly what we want.
//
// The libthai handle is created lazily on first call and leaked intentionally
// (a singleton for the lifetime of the process).
//
// Thai fork — see base/thirdparty/libthai/ for the library build.

#include "../include/lvtypes.h"
#include "../include/lvfnt.h"    // for LCHAR_ALLOW_WRAP_AFTER

#include <thai/thbrk.h>
#include <thai/thctype.h>

#include <stdlib.h>
#include <string.h>

namespace {

// Singleton ThBrk handle. NULL if libthai could not find its dictionary
// (in which case we silently no-op — the run stays unbroken, which is the
// same behaviour as upstream crengine).
ThBrk * g_thbrk = NULL;
bool    g_thbrk_tried = false;

ThBrk * get_thbrk() {
    if ( g_thbrk_tried )
        return g_thbrk;
    g_thbrk_tried = true;
    // th_brk_new(NULL) uses the dictionary search path compiled into libthai
    // plus the LIBTHAI_DICTDIR environment variable (KOReader's Android
    // launcher sets this to <datadir>/thai/ before loading crengine).
    g_thbrk = th_brk_new(NULL);
    return g_thbrk;
}

// Map one UTF-32 codepoint to a single TIS-620 byte.
// Thai block (U+0E01..U+0E5B) maps 1:1 to (0xA1..0xFB).
// Everything else collapses to '?' so libthai treats it as a separator
// (but we don't care what the separator char is — we only consume the
// returned positions, not the modified text).
inline unsigned char utf32_to_tis620(lChar32 c) {
    if ( c >= 0x0E01 && c <= 0x0E5B )
        return (unsigned char)(c - 0x0E01 + 0xA1);
    if ( c < 0x80 )
        return (unsigned char)c;
    return '?';
}

} // anonymous namespace

// Called by lvtextfm after the libunibreak pass for a span.
//   text:  UTF-32 string of the span (NOT null-terminated necessarily,
//          but we receive the length explicitly)
//   len:   number of lChar32 elements in text / flags
//   flags: parallel array of LCHAR_* bitflags (lUInt16); we OR in
//          LCHAR_ALLOW_WRAP_AFTER at each Thai word boundary position.
//
// Safe to call on a span containing zero Thai characters (fast-path exits
// in O(len) without touching libthai).
extern "C" void thai_dict_break(const lChar32 * text, int len, lUInt16 * flags) {
    if ( !text || !flags || len <= 1 )
        return;

    // Fast path: if the span contains no Thai codepoints, bail out.
    // lvtextfm already filters by Unicode range before calling us, but keep
    // the check in case a caller forgets.
    int thai_count = 0;
    for ( int i = 0; i < len; i++ ) {
        if ( text[i] >= 0x0E01 && text[i] <= 0x0E5B ) {
            thai_count++;
            if ( thai_count >= 2 ) // need at least 2 Thai chars for a break
                break;
        }
    }
    if ( thai_count < 2 )
        return;

    ThBrk * brk = get_thbrk();
    if ( !brk )
        return; // dictionary not available — silent no-op

    // Convert UTF-32 to a stack/heap TIS-620 buffer.
    // Most Thai pages fit in <4KB; fall back to malloc for larger spans.
    const int stack_cap = 4096;
    unsigned char stack_buf[stack_cap];
    unsigned char * tis = stack_buf;
    if ( len + 1 > stack_cap ) {
        tis = (unsigned char *)malloc((size_t)len + 1);
        if ( !tis )
            return;
    }
    for ( int i = 0; i < len; i++ )
        tis[i] = utf32_to_tis620(text[i]);
    tis[len] = 0;

    // Ask libthai for up to `len` break positions. pos[i] is the index
    // *before which* a break is allowed, relative to the start of tis[].
    // (libthai uses 1-based-past-word convention: pos=3 means a break
    // between tis[2] and tis[3].)
    int * positions = (int *)malloc(sizeof(int) * (size_t)len);
    if ( !positions ) {
        if ( tis != stack_buf ) free(tis);
        return;
    }
    int nfound = th_brk_find_breaks(brk, (const thchar_t *)tis, positions, len);

    for ( int i = 0; i < nfound; i++ ) {
        int p = positions[i];
        // Place the break flag on the char *before* the boundary, to match
        // the LCHAR_ALLOW_WRAP_AFTER semantics used by libunibreak upstream.
        if ( p >= 1 && p <= len )
            flags[p - 1] |= LCHAR_ALLOW_WRAP_AFTER;
    }

    free(positions);
    if ( tis != stack_buf )
        free(tis);
}

// Public helper so the Lua/FFI layer can override the dictionary search
// path at runtime (e.g. to point at Android's private data dir).
// Must be called before the first paragraph containing Thai is formatted.
extern "C" void thai_set_dict_path(const char * path) {
    if ( path && *path ) {
        // setenv(3) with overwrite=1 so later calls can change it
#ifdef _WIN32
        _putenv_s("LIBTHAI_DICTDIR", path);
#else
        setenv("LIBTHAI_DICTDIR", path, 1);
#endif
    }
    // Force re-init on the next break call.
    if ( g_thbrk ) {
        th_brk_delete(g_thbrk);
        g_thbrk = NULL;
    }
    g_thbrk_tried = false;
}
