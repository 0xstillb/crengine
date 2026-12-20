#pragma once
#include "thaiwordbreak.h"

namespace ThaiWordBreak {
inline bool digit(char32_t c) {
    return (c >= U'0' && c <= U'9') || (c >= U'๐' && c <= U'๙');
}
inline bool latin(char32_t c) {
    return (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z');
}
template<int N>
inline bool endsWith(const char32_t *s, int end, const char32_t (&word)[N]) {
    if (end < N-1) return false;
    for (int j=1; j<N; ++j)
        if (s[end-j] != word[N-1-j]) return false;
    return true;
}
// Only downgrade an existing opportunity. Never split a longer dictionary word.
inline bool preferJoined(const char32_t *s, int end) {
    switch (s[end-1]) {
        case U'ม': return endsWith(s,end,U"ความ");
        case U'ร': return endsWith(s,end,U"การ");
        case U'้': return endsWith(s,end,U"ผู้");
        case U'ะ': return endsWith(s,end,U"จะ");
        case U'่': return endsWith(s,end,U"ไม่");
        case U'ิ': return endsWith(s,end,U"มิ");
        case U'ง': return endsWith(s,end,U"กำลัง") || endsWith(s,end,U"ยังคง");
        default: return false;
    }
}
enum Boundary { Keep, Glue, Allow, PreferTogether };
// Called at a Thai run's outer edges, after the normal Unicode rules.
// Explicit spaces, joiners, soft hyphens and CSS controls stay with the formatter.
inline Boundary edge(const char32_t *s, int end, int len) {
    if (end <= 0 || end >= len) return Keep;
    char32_t a=s[end-1], b=s[end];
    if (isThaiChar(a)) {
        if (b==U'”' || b==U'’' || b==U'」' || b==U'』' || b==U'…' || b==U'!' || b==U'?')
            return Glue;
        if (digit(b) && (endsWith(s,end,U"บทที่") || endsWith(s,end,U"ขั้นที่") || endsWith(s,end,U"ระดับ")))
            return PreferTogether;
        if (latin(b) && (a < U'เ' || a > U'ไ')) return Allow;
    }
    if (isThaiChar(b)) {
        if (a==U'“' || a==U'‘' || a==U'「' || a==U'『') return Glue;
        if (digit(a)) return PreferTogether;
        if (latin(a) && ((b>=U'ก' && b<=U'ฮ') || (b>=U'เ' && b<=U'ไ'))) return Allow;
    }
    return Keep;
}
}
