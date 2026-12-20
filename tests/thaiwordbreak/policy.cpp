#include "thaiwordbreak.cpp"
#include "../include/thailinepolicy.h"
#include <cassert>
#include <set>
#include <iostream>
using namespace ThaiWordBreak;
static void collect(int pos, void *p) { static_cast<std::set<int>*>(p)->insert(pos+1); }
int main() {
    setMainDictPath("cr3gui/data/wordbreak/th_words.txt", "cr3gui/data/wordbreak/th_weak_words.txt");
    assert(setUserDict("cr3gui/data/wordbreak/th_fiction_words.txt") > 0);
    const auto stamp=getHash();
    // 26 subjects x 25 contexts. Check BOTH the inside and the end of each subject.
    int tested=0;
    for (std::u32string name : {U"สมชาย",U"ยูโดร่า",U"สปาร์กกี้",U"สวีหว่าน",U"เฉินเกอ",
            U"หลินต้ง",U"เซียวเหยียน",U"เซียวซวินเอ๋อร์",U"มู่เฉิน",U"ผู้ฝึกตน",
            U"ศิษย์พี่",U"ผู้อาวุโส",U"ฮูหยินรอง",U"นักผจญภัย",U"ราชามังกร",U"ดาร์กเอลฟ์",
            U"ราชันมังกร",U"นักเวทฝึกหัด",U"กิลด์มาสเตอร์",U"ผู้นำตระกูล",U"อาจารย์",
            U"เด็กๆ",U"หญิงสาว",U"แม่ทัพ",U"ฮูหยิน",U"จอมเวท"}) {
        for (std::u32string action : {U"เดินทางไปเชียงใหม่",U"หันหน้าไปดู",U"เดินทางกลับบ้าน",U"เดินเข้าจวน",
              U"ยกมือขึ้น",U"เปิดประตู",U"ถือกระบี่",U"ส่งกระบี่วิญญาณ",U"เดินออกไป",U"เป็นอาจารย์",
              U"เป็นนักแสดง",U"เปิดหน้าต่างสถานะ",U"นำไอเท็มบ็อกซ์มา",U"อ่านหนังสือ",U"กำลังเล่น",
              U"เดินทางไปกรุงเทพฯ",U"หลอมโอสถ",U"มองท้องฟ้า",U"กลับบ้าน",U"หันหน้าไปทางประตู",
              U"ส่งจดหมาย",U"เปิดหน้าต่าง",U"นั่งลง",U"ยืนอยู่",U"เดินทางไปเมืองหลวง"}) {
            auto s=name+action;
            std::set<int> found;
            findBreaks(s.data(),s.size(),collect,&found,collect);
            if (found.empty() || *found.begin() != (int)name.size()) {
                std::cerr << "Unexpected first break in case " << tested << "\n";
                return 1;
            }
            ++tested;
        }
    }
    for (std::u32string word : {U"ความ",U"การ",U"ไม่",U"ผู้",U"กำลัง",U"จะ",U"ยังคง"})
        assert(preferJoined(word.data(),word.size()));
    assert(!preferJoined(U"มา",2));
    auto check=[](std::u32string left,std::u32string right,Boundary expected) {
        auto s=left+right;
        assert(edge(s.data(),left.size(),s.size()) == expected);
    };
    check(U"“",U"เขา",Glue); check(U"เจ้า",U"”",Glue);
    check(U"บทที่",U"125",PreferTogether); check(U"๑๒",U"ปี",PreferTogether);
    check(U"อ่าน",U"KOReader",Allow); check(U"Kindle",U"ทุกวัน",Allow);
    check(U"เขา",U"\u200b",Keep); check(U"เขา",U"\u2060",Keep);
    check(U"เขา",U"\u00ad",Keep); check(U"เขา",U"\u00a0",Keep);
    for (std::u32string s : {U"น้ำ",U"นํ้า",U"น้ํา",U"ฮ่าฮ่าฮ่า",U"กรุงเทพฯ",U"เด็กๆ",U"ตากลม",U"ความหวาดกลัว"}) {
        std::set<int> found;
        findBreaks(s.data(),s.size(),collect,&found,collect);
        assert(found.empty());
    }
    // Both นักแสดง|นำ and นัก|แสดงนำ are optimal. Do not split either reading.
    std::u32string ambiguous=U"นักแสดงนำไอเท็มบ็อกซ์มา";
    std::set<int> offsets;
    findBreaks(ambiguous.data(),ambiguous.size(),collect,&offsets,collect);
    assert(!offsets.empty() && *offsets.begin() == (int)std::u32string(U"นักแสดงนำ").size());
    release();
    assert(stamp == getHash());
    setUserDictFromBuffer(nullptr,0);
    assert(stamp != getHash());
    std::cout << tested << " subject/context pairs and policy checks passed\n";
}
