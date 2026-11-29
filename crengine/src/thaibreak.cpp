// Thai word boundaries for crengine's libunibreak layout pass.

#include "../include/lvtypes.h"
#include "../include/lvfnt.h"

#include <thai/thbrk.h>

#include <stdlib.h>

namespace {

static ThBrk * g_thbrk       = NULL;
static bool    g_thbrk_tried = false;

static ThBrk * get_thbrk() {
    if (g_thbrk_tried) return g_thbrk;
    g_thbrk_tried = true;
    // th_brk_new(NULL) uses the dictionary search path compiled into
    // libthai plus LIBTHAI_DICTDIR, set by credocument.lua before layout.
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

} // namespace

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

    thai_dict_break_libthai(text, len, flags);
}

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
