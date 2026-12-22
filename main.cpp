#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace {

constexpr int kWidth = 640;
constexpr int kHeight = 360;
constexpr int kFps = 30;
constexpr double kAssumedHfovDeg = 62.0; 
constexpr int kMinAreaPx = 250;          

struct HsvRange {
    cv::Scalar lo;
    cv::Scalar hi;
};

struct Target {
    std::string name;
    std::vector<HsvRange> ranges;
    cv::Scalar draw;               
    cv::Point2f smooth{-1.f, -1.f};  
    int seen = 0;
    int missed = 0;
};

struct ClickState {
    cv::Point point{-1, -1};
    bool clicked = false;
};

void onMouse(int event, int x, int y, int, void* userdata) {
    if (event != cv::EVENT_LBUTTONDOWN) return;
    auto* s = static_cast<ClickState*>(userdata);
    s->point = {x, y};
    s->clicked = true;
}

long rssMb() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return -1;
    return long(pmc.PeakWorkingSetSize / (1024 * 1024));
#else
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
#if defined(__APPLE__)
    return ru.ru_maxrss / (1024 * 1024);  
#else
    return ru.ru_maxrss / 1024; 
#endif
#endif
}

int medianOf(std::vector<int>& v) {
    if (v.empty()) return 0;
    const size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<long>(mid), v.end());
    return v[mid];
}

struct ColourName {
    const char* full;
    const char* shortName;  
    int score;              
};

ColourName classifyColour(cv::Vec3b bgr, cv::Vec3b hsv) {
    const int b = bgr[0], g = bgr[1], r = bgr[2];
    const int h = hsv[0], s = hsv[1], v = hsv[2];
    if (v < 32) return {"black", "black", 92};
    if (s < 26) {
        const int score = 97 - s / 2;
        if (v > 212) return {"white", "white", score};
        if (v > 165) return {"light grey", "l-gry", score};
        if (v > 110) return {"grey", "grey", score};
        if (v > 60) return {"dark grey", "d-gry", score};
        return {"near black", "black", score};
    }
    if (h >= 3 && h <= 22 && s >= 30 && s <= 170 && v >= 60 &&
        r > g && g >= b && r - b > 12)
        return {"warm brown (skin-like)", "skin", 80};
    if (h >= 5 && h <= 27 && v < 140 && s >= 35)
        return {v < 75 ? "dark brown" : "brown", "brown", 85};
    if (h >= 28 && h <= 82 && v < 100 && s < 150)
        return {"dark brown-green (shadow)", "d-brn", 72};
    if (s < 85) {
        if (h >= 28 && h <= 82) return {"brown-green tint", "d-brn", 70};
        if (h >= 83 && h <= 130) return {"blue-grey", "b-gry", 70};
        if (h >= 131 && h <= 171) return {"pink-grey", "p-gry", 70};
        return {"warm grey", "w-gry", 70};
    }
    if (h >= 21 && h <= 40 && !(r > 130 && g > 110 && b < r - 50))
        return {"brown", "brown", 78};  /
    if (h >= 37 && h <= 82 && !(g > r + 14 && g > b + 14 && v > 75))
        return {"dark brown-green (shadow)", "d-brn", 74};
    if (s < 55) {
        if (h >= 37 && h <= 92) return {"green-grey", "g-gry", 72};
        if (h >= 93 && h <= 130) return {"blue-grey", "b-gry", 72};
        if (h >= 131 && h <= 171) return {"pink-grey", "p-gry", 72};
        return {"warm grey", "w-gry", 72};
    }
    const char* base = "red"; const char* sh = "red";
    if (h >= 6 && h <= 11) { base = "red-orange"; sh = "r-org"; }
    else if (h >= 12 && h <= 20) { base = "orange"; sh = "orng"; }
    else if (h >= 21 && h <= 27) { base = "amber"; sh = "amber"; }
    else if (h >= 28 && h <= 36) { base = "yellow"; sh = "yelw"; }
    else if (h >= 37 && h <= 48) { base = "yellow-green"; sh = "y-grn"; }
    else if (h >= 49 && h <= 78) { base = "green"; sh = "green"; }
    else if (h >= 79 && h <= 92) { base = "teal"; sh = "teal"; }
    else if (h >= 93 && h <= 102) { base = "cyan"; sh = "cyan"; }
    else if (h >= 103 && h <= 112) { base = "sky blue"; sh = "sky"; }
    else if (h >= 113 && h <= 130) { base = "blue"; sh = "blue"; }
    else if (h >= 131 && h <= 145) { base = "violet"; sh = "viol"; }
    else if (h >= 146 && h <= 160) { base = "magenta"; sh = "magn"; }
    else if (h >= 161 && h <= 171) { base = "pink"; sh = "pink"; }
    const int score = std::clamp(62 + s / 8, 55, 98);
    if (v < 70) return {"dark colour (see HSV)", sh, score};
    if (v > 205) return {"light colour (see HSV)", sh, score};
    return {base, sh, score};
}

bool sampleMedian(const cv::Mat& bgr, const cv::Mat& hsv, cv::Point p,
                  cv::Vec3b& outBgr, cv::Vec3b& outHsv) {
    const int r = 5;
    const int x0 = std::max(0, p.x - r), y0 = std::max(0, p.y - r);
    const int x1 = std::min(bgr.cols - 1, p.x + r);
    const int y1 = std::min(bgr.rows - 1, p.y + r);
    if (x1 <= x0 || y1 <= y0) return false;
    std::vector<int> ch[6];
    for (auto& c : ch) c.reserve(121);
    for (int y = y0; y <= y1; ++y) {
        const cv::Vec3b* rb = bgr.ptr<cv::Vec3b>(y);
        const cv::Vec3b* rh = hsv.ptr<cv::Vec3b>(y);
        for (int x = x0; x <= x1; ++x) {
            for (int i = 0; i < 3; ++i) {
                ch[i].push_back(rb[x][i]);
                ch[3 + i].push_back(rh[x][i]);
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        outBgr[i] = static_cast<uchar>(medianOf(ch[i]));
        outHsv[i] = static_cast<uchar>(medianOf(ch[3 + i]));
    }
    return true;
}

bool sampleTarget(const cv::Mat& hsv, cv::Point p, Target& out) {
    const int r = 5;
    const int x0 = std::max(0, p.x - r), y0 = std::max(0, p.y - r);
    const int x1 = std::min(hsv.cols - 1, p.x + r);
    const int y1 = std::min(hsv.rows - 1, p.y + r);
    if (x1 <= x0 || y1 <= y0) return false;

    std::vector<int> hs, ss, vs;
    hs.reserve(121); ss.reserve(121); vs.reserve(121);
    for (int y = y0; y <= y1; ++y) {
        const cv::Vec3b* row = hsv.ptr<cv::Vec3b>(y);
        for (int x = x0; x <= x1; ++x) {
            hs.push_back(row[x][0]);
            ss.push_back(row[x][1]);
            vs.push_back(row[x][2]);
        }
    }
    const int h = medianOf(hs), s = medianOf(ss), v = medianOf(vs);
    const int sLo = std::max(35, s - 75);
    const int vLo = std::max(25, v - 80);
    const int hLo = h - 12, hHi = h + 12;

    out.name = "target";
    out.draw = cv::Scalar(255, 255, 255);
    out.smooth = {-1.f, -1.f};
    out.seen = 0;
    out.missed = 0;
    out.ranges.clear();
    if (hLo < 0) {  
        out.ranges.push_back({{0, sLo, vLo}, {hHi, 255, 255}});
        out.ranges.push_back({{hLo + 180, sLo, vLo}, {179, 255, 255}});
    } else if (hHi > 179) {
        out.ranges.push_back({{hLo, sLo, vLo}, {179, 255, 255}});
        out.ranges.push_back({{0, sLo, vLo}, {hHi - 180, 255, 255}});
    } else {
        out.ranges.push_back({{hLo, sLo, vLo}, {hHi, 255, 255}});
    }
    std::cout << "Sampled HSV median = (" << h << ", " << s << ", " << v
              << ")  S>=" << sLo << " V>=" << vLo << "\n";
    return true;
}

struct LightController {
    double mean = 118.0;
    double gamma = 1.0;       
    double wb[3] = {1.0, 1.0, 1.0};  
    double blackOff[3] = {0, 0, 0};  
    bool lowContrast = false;
    cv::Mat lut;              
    double lutGamma = -1.0;
    double lutWb[3] = {-1.0, -1.0, -1.0};
    double lutOff[3] = {-1.0, -1.0, -1.0};

    void measure(const cv::Mat& frame, cv::Mat& small, cv::Mat& gray) {
        cv::resize(frame, small, cv::Size(80, 45), 0, 0, cv::INTER_AREA);
        cv::cvtColor(small, gray, cv::COLOR_BGR2GRAY);

        int hist[256] = {0};
        long sum = 0;
        for (int y = 0; y < gray.rows; ++y) {
            const uchar* row = gray.ptr<uchar>(y);
            for (int x = 0; x < gray.cols; ++x) {
                hist[row[x]]++;
                sum += row[x];
            }
        }
        const int n = gray.rows * gray.cols;
        mean = 0.7 * mean + 0.3 * (static_cast<double>(sum) / n);

        int cum = 0, p5 = 0, p95 = 255;
        for (int i = 0; i < 256; ++i) {
            cum += hist[i];
            if (cum >= n * 5 / 100 && p5 == 0) p5 = i;
            if (cum >= n * 95 / 100) { p95 = i; break; }
        }
        if (p95 - p5 < 45) lowContrast = true;  
        else if (p95 - p5 > 90) lowContrast = false; 

        double target = 1.0;
        if (mean < 95.0 || mean > 140.0) {
            const double m = std::clamp(mean, 20.0, 240.0);
            target = std::log(118.0 / 255.0) / std::log(m / 255.0);
            target = std::clamp(target, 0.55, 1.90);
        }
        gamma += 0.18 * (target - gamma);  /

=        double sumC[3] = {0, 0, 0};
        double sumDark[3] = {0, 0, 0};
        int neutral = 0, dark = 0;
        for (int y = 0; y < small.rows; ++y) {
            const cv::Vec3b* row = small.ptr<cv::Vec3b>(y);
            for (int x = 0; x < small.cols; ++x) {
                const int bb = row[x][0], gg = row[x][1], rr = row[x][2];
                const int mx = std::max({bb, gg, rr});
                const int mn = std::min({bb, gg, rr});
                const int avg = (bb + gg + rr) / 3;
                if (mx - mn < 30 && avg > 105 && avg < 245) {
                    sumC[0] += bb; sumC[1] += gg; sumC[2] += rr;
                    ++neutral;
                }
                if (avg < 48) {  
                    sumDark[0] += bb; sumDark[1] += gg; sumDark[2] += rr;
                    ++dark;
                }
            }
        }
        if (neutral > 80) {
            const double avgAll =
                (sumC[0] + sumC[1] + sumC[2]) / (3.0 * neutral);
            for (int i = 0; i < 3; ++i) {
                const double chAvg = sumC[i] / neutral;
                if (chAvg < 10) continue;
                const double targetGain =
                    std::clamp(avgAll / chAvg, 0.78, 1.30);
                wb[i] += 0.12 * (targetGain - wb[i]);  
            }
        }
        if (dark > 60) {
            for (int i = 0; i < 3; ++i) {
                const double targetOff =
                    std::clamp(sumDark[i] / dark - 10.0, 0.0, 16.0);
                blackOff[i] += 0.10 * (targetOff - blackOff[i]);
            }
        }
    }

    void applyGamma(cv::Mat& frame) {
        const bool needGamma = std::abs(gamma - 1.0) >= 0.07;
        const bool needWb = std::abs(wb[0] - 1.0) > 0.03 ||
                            std::abs(wb[1] - 1.0) > 0.03 ||
                            std::abs(wb[2] - 1.0) > 0.03 ||
                            blackOff[0] > 2 || blackOff[1] > 2 ||
                            blackOff[2] > 2;
        if (!needGamma && !needWb) return;  
        bool rebuild = std::abs(gamma - lutGamma) > 0.02;
        for (int i = 0; i < 3; ++i)
            if (std::abs(wb[i] - lutWb[i]) > 0.01 ||
                std::abs(blackOff[i] - lutOff[i]) > 0.5) rebuild = true;
        if (rebuild) {
            lut.create(1, 256, CV_8UC3);
            for (int i = 0; i < 256; ++i) {
                for (int c = 0; c < 3; ++c) {
                    const double shifted =
                        std::max(0.0, i - blackOff[c]) * 255.0 /
                        std::max(1.0, 255.0 - blackOff[c]);
                    const double base =
                        255.0 * std::pow(shifted / 255.0, gamma);
                    lut.at<cv::Vec3b>(i)[c] =
                        cv::saturate_cast<uchar>(base * wb[c]);
                }
            }
            lutGamma = gamma;
            for (int i = 0; i < 3; ++i) {
                lutWb[i] = wb[i];
                lutOff[i] = blackOff[i];
            }
        }
        cv::LUT(frame, lut, frame);
    }

    int sFloor() const { return mean < 70 ? 45 : (mean > 175 ? 95 : 70); }
    int vFloor() const { return mean < 70 ? 25 : (mean > 175 ? 55 : 40); }
};

std::vector<Target> presetTargets() {
    return {
        {"red",    {{{0, 70, 40}, {8, 255, 255}},
                    {{170, 70, 40}, {179, 255, 255}}}, {0, 0, 255}},
        {"orange", {{{9, 80, 50}, {22, 255, 255}}},    {0, 140, 255}},
        {"yellow", {{{23, 80, 50}, {35, 255, 255}}},   {0, 255, 255}},
        {"green",  {{{36, 60, 40}, {85, 255, 255}}},   {0, 255, 0}},
        {"blue",   {{{90, 70, 40}, {130, 255, 255}}},  {255, 0, 0}},
        {"purple", {{{131, 60, 40}, {165, 255, 255}}}, {255, 0, 255}},
    };
}

}  
int main() {
    cv::VideoCapture cap(0, cv::CAP_ANY);
    if (!cap.isOpened()) cap.open(0);
    if (!cap.isOpened()) {
        std::cerr << "Camera 0 not opened. Check: ls /dev/video* ; "
                     "v4l2-ctl --list-formats-ext\n";
        return 1;
    }
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, kWidth);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, kHeight);
    cap.set(cv::CAP_PROP_FPS, kFps);
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);  
    cap.set(cv::CAP_PROP_AUTO_EXPOSURE, 3);  
    cap.set(cv::CAP_PROP_AUTO_WB, 1);
    std::cout << "Camera actual: " << cap.get(cv::CAP_PROP_FRAME_WIDTH)
              << "x" << cap.get(cv::CAP_PROP_FRAME_HEIGHT)
              << " @ " << cap.get(cv::CAP_PROP_FPS) << " fps"
              << "  autoExposure=" << cap.get(cv::CAP_PROP_AUTO_EXPOSURE)
              << " autoWB=" << cap.get(cv::CAP_PROP_AUTO_WB) << "\n"
              << "Click an object to sample its exact colour. q=quit\n";

    std::vector<Target> targets = presetTargets();
    Target sampled;
    bool hasSampled = false;
    bool targetOnly = false;
    bool showMask = false;
    bool showGrid = true;   
    bool showDetail = true; 
    bool showObjects = false;  
    cv::Point detailPoint{kWidth / 2, kHeight / 2};

    cv::Mat frame, blurred, hsv, mask, mask2, combined, labels, stats,
        centroids, small, gray, gridBgr, gridHsv;
    std::vector<cv::Vec3f> gridSmooth(12 * 7, cv::Vec3f(-1, -1, -1));
    std::vector<cv::Mat> channels(3);
    const cv::Mat kernel =
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
    LightController light;

    ClickState click;
    cv::namedWindow("Smart Robot Vision", cv::WINDOW_AUTOSIZE);
    cv::setMouseCallback("Smart Robot Vision", onMouse, &click);

    double fpsEma = 0.0, msEma = 0.0;
    long frameNo = 0;
    auto prev = std::chrono::steady_clock::now();

    while (true) {
        if (!cap.read(frame) || frame.empty()) {
            std::cerr << "Frame grab failed\n";
            break;
        }
        const auto t0 = std::chrono::steady_clock::now();
        ++frameNo;

        if (frameNo % 10 == 1) light.measure(frame, small, gray);
        light.applyGamma(frame);

        cv::medianBlur(frame, blurred, 3);
        cv::cvtColor(blurred, hsv, cv::COLOR_BGR2HSV);
        if (light.lowContrast) {  
            cv::split(hsv, channels);
            clahe->apply(channels[2], channels[2]);
            cv::merge(channels, hsv);
        }

        if (click.clicked) {
            click.clicked = false;
            detailPoint = click.point;
            showDetail = true;
            if (sampleTarget(hsv, click.point, sampled)) {
                hasSampled = true;
                targetOnly = true;
            }
        }

        if (showMask) {
            combined.create(hsv.size(), CV_8UC1);
            combined.setTo(0);
        }
        const int sFloor = light.sFloor();
        const int vFloor = light.vFloor();

        auto process = [&](Target& t) {
            bool first = true;
            for (auto r : t.ranges) {
                r.lo[1] = std::max(r.lo[1], static_cast<double>(sFloor));
                r.lo[2] = std::max(r.lo[2], static_cast<double>(vFloor));
                if (first) {
                    cv::inRange(hsv, r.lo, r.hi, mask);
                    first = false;
                } else {
                    cv::inRange(hsv, r.lo, r.hi, mask2);
                    cv::bitwise_or(mask, mask2, mask);
                }
            }
            cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
            cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
            if (showMask) cv::bitwise_or(combined, mask, combined);

            const int n = cv::connectedComponentsWithStats(
                mask, labels, stats, centroids, 8, CV_32S);
            int best = -1, bestArea = 0;
            for (int i = 1; i < n; ++i) {
                const int area = stats.at<int>(i, cv::CC_STAT_AREA);
                const int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
                const int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
                if (area < kMinAreaPx || w < 12 || h < 12) continue;
                if (static_cast<double>(area) / (w * h) < 0.25) continue;
                if (area > bestArea) { bestArea = area; best = i; }
            }

            if (best < 0) {
                if (++t.missed > 5) { t.seen = 0; t.smooth = {-1.f, -1.f}; }
                return;
            }
            t.missed = 0;
            ++t.seen;
            const cv::Point2f c(
                static_cast<float>(centroids.at<double>(best, 0)),
                static_cast<float>(centroids.at<double>(best, 1)));
            t.smooth = (t.smooth.x < 0)
                           ? c
                           : 0.6f * c + 0.4f * t.smooth;  
            if (t.seen < 2) return;  

            const int x = stats.at<int>(best, cv::CC_STAT_LEFT);
            const int y = stats.at<int>(best, cv::CC_STAT_TOP);
            const int w = stats.at<int>(best, cv::CC_STAT_WIDTH);
            const int h = stats.at<int>(best, cv::CC_STAT_HEIGHT);
            const double fill = static_cast<double>(bestArea) / (w * h);
            const double nx = (t.smooth.x - frame.cols / 2.0) /
                              (frame.cols / 2.0);   
            const double ny = (t.smooth.y - frame.rows / 2.0) /
                              (frame.rows / 2.0);
            const double steerDeg = nx * kAssumedHfovDeg / 2.0;

            cv::rectangle(frame, {x, y, w, h}, t.draw, 2);
            cv::circle(frame, t.smooth, 4, t.draw, -1);
            char label[128];
            std::snprintf(label, sizeof(label),
                          "%s fill %.0f%% area %d x %+.2f y %+.2f steer %+.1fdeg",
                          t.name.c_str(), fill * 100.0, bestArea, nx, ny,
                          steerDeg);
            cv::putText(frame, label, {x, std::max(16, y - 6)},
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, t.draw, 2);
        };

        if (showObjects) {
            if (targetOnly && hasSampled) {
                process(sampled);
            } else {
                for (auto& t : targets) process(t);
            }
        }

        if (showGrid && !showMask) {
            const int cellW = frame.cols / 12;
            const int cellH = frame.rows / 7;
            for (int gy = 0; gy < 7; ++gy) {
                for (int gx = 0; gx < 12; ++gx) {
                    const int cx = gx * cellW + cellW / 2;
                    const int cy = gy * cellH + cellH / 2;
                    const int ox = cellW / 4, oy = cellH / 4;
                    const cv::Point pts[5] = {{cx, cy}, {cx - ox, cy - oy},
                                              {cx + ox, cy - oy},
                                              {cx - ox, cy + oy},
                                              {cx + ox, cy + oy}};
                    int chB[5], chG[5], chR[5], chH[5], chS[5], chV[5];
                    for (int k = 0; k < 5; ++k) {
                        const cv::Vec3b pb =
                            blurred.at<cv::Vec3b>(pts[k].y, pts[k].x);
                        const cv::Vec3b ph =
                            hsv.at<cv::Vec3b>(pts[k].y, pts[k].x);
                        chB[k] = pb[0]; chG[k] = pb[1]; chR[k] = pb[2];
                        chH[k] = ph[0]; chS[k] = ph[1]; chV[k] = ph[2];
                    }
                    auto med5 = [](int* a) {
                        std::nth_element(a, a + 2, a + 5);
                        return a[2];
                    };
                    const cv::Vec3b cellBgr((uchar)med5(chB),
                                            (uchar)med5(chG),
                                            (uchar)med5(chR));
                    const cv::Vec3b cellHsv((uchar)med5(chH),
                                            (uchar)med5(chS),
                                            (uchar)med5(chV));
                    const int idx = gy * 12 + gx;
                    cv::Vec3f& sm = gridSmooth[idx];
                    if (sm[0] < 0)
                        sm = cv::Vec3f(cellBgr[0], cellBgr[1], cellBgr[2]);
                    else
                        for (int c = 0; c < 3; ++c)
                            sm[c] += 0.35f * (cellBgr[c] - sm[c]);
                    const cv::Vec3b smoothBgr((uchar)sm[0], (uchar)sm[1],
                                              (uchar)sm[2]);
                    const ColourName name =
                        classifyColour(smoothBgr, cellHsv);
                    cv::rectangle(frame, {cx - 8, cy - 16, 16, 16},
                                  cv::Scalar(smoothBgr[0], smoothBgr[1],
                                             smoothBgr[2]),
                                  cv::FILLED);
                    cv::rectangle(frame, {cx - 8, cy - 16, 16, 16},
                                  cv::Scalar(255, 255, 255), 1);
                    cv::rectangle(frame, {cx - 20, cy + 2, 42, 15},
                                  cv::Scalar(0, 0, 0), cv::FILLED);
                    cv::putText(frame, name.shortName, {cx - 18, cy + 14},
                                cv::FONT_HERSHEY_SIMPLEX, 0.38,
                                cv::Scalar(255, 255, 255), 1);
                }
            }
        }

        if (showDetail && !showMask) {
            cv::Vec3b medBgr, medHsv;
            if (sampleMedian(blurred, hsv, detailPoint, medBgr, medHsv)) {
                const ColourName name = classifyColour(medBgr, medHsv);
                cv::rectangle(frame, {detailPoint.x - 11, detailPoint.y - 11,
                                      22, 22},
                              cv::Scalar(0, 255, 255), 2);
                cv::rectangle(frame, {6, frame.rows - 92, 300, 86}, cv::Scalar(0, 0, 0),
                              cv::FILLED);
                cv::rectangle(frame, {14, frame.rows - 82, 26, 26},
                              cv::Scalar(medBgr[0], medBgr[1], medBgr[2]),
                              cv::FILLED);
                char line[160];
                std::snprintf(line, sizeof(line), "%s  score %d",
                              name.full, name.score);
                cv::putText(frame, line, {48, frame.rows - 64},
                            cv::FONT_HERSHEY_SIMPLEX, 0.55,
                            cv::Scalar(0, 255, 255), 2);
                std::snprintf(line, sizeof(line),
                              "RGB %d,%d,%d  HSV %d,%d,%d", medBgr[2],
                              medBgr[1], medBgr[0], medHsv[0], medHsv[1],
                              medHsv[2]);
                cv::putText(frame, line, {14, frame.rows - 36},
                            cv::FONT_HERSHEY_SIMPLEX, 0.48,
                            cv::Scalar(255, 255, 255), 1);
                std::snprintf(line, sizeof(line),
                              "sat %s  light %s  WB %.2f/%.2f/%.2f",
                              medHsv[1] < 26 ? "grey-family"
                                             : (medHsv[1] < 80 ? "dull"
                                                               : "vivid"),
                              medHsv[2] < 70 ? "dark"
                                             : (medHsv[2] > 205 ? "bright"
                                                                : "mid"),
                              light.wb[2], light.wb[1], light.wb[0]);
                cv::putText(frame, line, {14, frame.rows - 14},
                            cv::FONT_HERSHEY_SIMPLEX, 0.48,
                            cv::Scalar(255, 255, 255), 1);
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double instFps =
            1000.0 / std::max(0.1, std::chrono::duration<double, std::milli>(
                                       t1 - prev).count());
        prev = t1;
        fpsEma = fpsEma == 0 ? instFps : 0.9 * fpsEma + 0.1 * instFps;
        msEma = msEma == 0 ? ms : 0.9 * msEma + 0.1 * ms;

        char hud[160];
        std::snprintf(hud, sizeof(hud),
                      "%.1f FPS  proc %.1f ms  peakRSS %ld MB  light %.0f  "
                      "gamma %.2f%s",
                      fpsEma, msEma, rssMb(), light.mean, light.gamma,
                      light.lowContrast ? "  CLAHE" : "");
        cv::rectangle(frame, {0, 0, frame.cols, 30}, cv::Scalar(0, 0, 0),
                      cv::FILLED);
        cv::putText(frame, hud, {8, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    cv::Scalar(0, 255, 255), 2);

        cv::imshow("Smart Robot Vision", showMask ? combined : frame);
        const int key = cv::waitKey(1) & 0xFF;
        if (key == 'q' || key == 27) break;
        if (key == 'm') showMask = !showMask;
        if (key == 'g') showGrid = !showGrid;
        if (key == 'd') showDetail = !showDetail;
        if (key == 'o') showObjects = !showObjects;
        if (key == 'a') targetOnly = false;
        if (key == 't' && hasSampled) targetOnly = true;
        if (key == 'c') {
            if (sampleTarget(hsv, {hsv.cols / 2, hsv.rows / 2}, sampled)) {
                hasSampled = true;
                targetOnly = true;
            }
        }
    }
    return 0;
}
