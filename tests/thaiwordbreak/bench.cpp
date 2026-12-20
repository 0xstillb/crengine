// Run from the crengine root. Warm timings exclude I/O and dictionary construction.
#include "thaiwordbreak.cpp"
#include <chrono>
#include <iostream>
using namespace ThaiWordBreak;
using Clock = std::chrono::steady_clock;
static int count = 0;
static void mark(int, void*) { ++count; }
int main() {
    setMainDictPath("cr3gui/data/wordbreak/th_words.txt", "cr3gui/data/wordbreak/th_weak_words.txt");
    if (setUserDict("cr3gui/data/wordbreak/th_fiction_words.txt") <= 0) return 2;
    std::u32string paragraph;
    for (int i=0; i<8; ++i)
        paragraph += U"หญิงสาวเดินทางไปเชียงใหม่ เขาหันหน้ากลับมามองก่อนจะเดินออกไป “วันนี้เราจะไปที่ไหน” เด็กๆกำลังเล่นอยู่ในบ้าน บทที่ 125 KOReader ";
    auto run = [&] {
        findBreaks(paragraph.data(), paragraph.size(), mark, nullptr, mark);
    };
    auto start = Clock::now();
    run();
    std::cout << "cold_ms=" << std::chrono::duration<double,std::milli>(Clock::now()-start).count() << "\n";
    double times[7];
    for (double &t : times) {
        start = Clock::now();
        for (int i=0;i<1000;++i) run();
        t = std::chrono::duration<double,std::nano>(Clock::now()-start).count()/(1000*paragraph.size());
    }
    std::sort(times,times+7);
    std::cout << "median_ns/char=" << times[3] << " marks=" << count << " edge_bytes=" << sizeof(Edge) << "\n";
    return count == 0;
}
