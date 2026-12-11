#include <SDL.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "draw.h"
#include "player.h"

namespace {

constexpr Uint32 kHideDelayMs = 2500;
constexpr Uint32 kDragSeekIntervalMs = 100;
constexpr float kCellGap = 2.0f;
constexpr double kBoxAspect = 16.0 / 9.0;
constexpr float kToolbarH = 36.0f;

constexpr SDL_Color kBackground{20, 20, 20, 255};
constexpr SDL_Color kToolbarBg{36, 36, 36, 255};
constexpr SDL_Color kBlack{0, 0, 0, 255};
constexpr SDL_Color kWhite{255, 255, 255, 255};
constexpr SDL_Color kBarBg{0, 0, 0, 170};
constexpr SDL_Color kTrack{255, 255, 255, 80};
constexpr SDL_Color kAccent{62, 166, 255, 255};
constexpr SDL_Color kHint{90, 90, 90, 255};

struct Cell {
    std::unique_ptr<Player> player;
    SDL_Texture* tex = nullptr;
    int texW = 0;
    int texH = 0;
    Uint32 texFmt = 0;
    Uint32 lastMove = 0;

    ~Cell() {
        if (tex) SDL_DestroyTexture(tex);
    }
};

struct CellLayout {
    SDL_FRect box;
    SDL_FRect video;
    SDL_FRect close;
    SDL_FRect bar;
    SDL_FRect play;
    SDL_FRect seek;   // クリック判定領域（バーの高さいっぱい）
    SDL_FRect speaker;
    SDL_FRect vol;    // クリック判定領域
    float seekKnob;   // つまみの半径
    float volKnob;
    float textX;
    float textScale;
    bool showTime;
};

enum class DragKind { None, Seek, Volume };

// lastClickTarget_ に入れる、セル以外の領域を表す目印
// 値を変えておき、定数を統合する最適化でも同じアドレスにまとめられないようにする
const char kToolbarArea = 'T';
const char kEmptyArea = 'E';

bool contains(const SDL_FRect& r, float x, float y) {
    return x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h;
}

SDL_FRect fitAspect(const SDL_FRect& outer, double aspect) {
    float w = outer.w;
    float h = float(w / aspect);
    if (h > outer.h) {
        h = outer.h;
        w = float(h * aspect);
    }
    return {outer.x + (outer.w - w) * 0.5f, outer.y + (outer.h - h) * 0.5f, w, h};
}

// 1 本なら全面、2 本なら左右、それ以降は n^2 を超えたら (n+1)^2 分割
void gridDims(int n, int& cols, int& rows) {
    if (n <= 1) {
        cols = rows = 1;
    } else if (n == 2) {
        cols = 2;
        rows = 1;
    } else {
        int k = int(std::ceil(std::sqrt(double(n)) - 1e-9));
        cols = rows = k;
    }
}

std::string formatTime(double sec, bool withHours) {
    int t = std::max(0, int(sec));
    char buf[32];
    if (withHours) {
        std::snprintf(buf, sizeof(buf), "%d:%02d:%02d", t / 3600, (t / 60) % 60, t % 60);
    } else {
        std::snprintf(buf, sizeof(buf), "%d:%02d", t / 60, t % 60);
    }
    return buf;
}

std::string timeLabel(double pos, double dur) {
    bool h = dur >= 3600.0;
    return formatTime(pos, h) + " / " + formatTime(dur, h);
}

// つまみの半径ぶん内側をトラックとして扱い、端までドラッグしやすくする
double trackFraction(const SDL_FRect& area, float knob, float x) {
    float x0 = area.x + knob, w = area.w - knob * 2;
    if (w <= 0) return 0.0;
    return std::clamp(double(x - x0) / w, 0.0, 1.0);
}

class App {
public:
    ~App();
    bool init();
    void run(int argc, char** argv);

private:
    static void audioCallback(void* userdata, Uint8* stream, int len);

    void openFile(const std::string& path);
    void closeCell(size_t index);
    void toggleFullscreen();
    void setFullscreen(bool on);
    bool isFullscreen() const;
    float toolbarHeight() const;
    SDL_FRect muteButtonRect() const;
    void handleEvent(const SDL_Event& e);
    void onMouseDown(const SDL_MouseButtonEvent& b);
    void onMouseMotion(int x, int y);
    void updateDrag(int x);
    void endDrag();
    int cellAt(float x, float y) const;
    void updateLayouts();
    CellLayout computeLayout(size_t index, int winW, int winH) const;
    bool controlsVisible(const Cell& c, const CellLayout& l) const;
    void uploadFrames();
    void render();
    void renderCell(Cell& c, const CellLayout& l);
    void renderDropHint();
    void renderToolbar();
    void drawSpeaker(const SDL_FRect& sp, bool muted);
    void drawSlider(const SDL_FRect& area, float knob, float thickness, float frac,
                    SDL_Color fill);

    SDL_Window* win_ = nullptr;
    SDL_Renderer* ren_ = nullptr;
    SDL_AudioDeviceID audio_ = 0;
    std::vector<std::unique_ptr<Cell>> cells_;
    // cells_ と同じ並びの配置。描画の直前に毎回まとめて計算し、クリック判定などは
    // その結果を使う（画面に出ている配置で判定するため）。動画の追加・削除や
    // 画面サイズの変化では、同じイベント処理中の判定のために次の描画を待たず計算し直す
    std::vector<CellLayout> layouts_;

    int mouseX_ = -1;
    int mouseY_ = -1;
    DragKind drag_ = DragKind::None;
    Cell* dragCell_ = nullptr;
    double dragPos_ = 0.0;
    Uint32 lastDragSeek_ = 0;
    // 直前の左クリックが何の上だったか。ダブルクリック判定に使う（セルなら Cell*）
    const void* lastClickTarget_ = nullptr;
    bool running_ = true;
    // オーディオスレッドからも読むため atomic
    std::atomic<bool> muteAll_{false};
};

App::~App() {
    if (audio_) SDL_CloseAudioDevice(audio_);
    // テクスチャはレンダラより先に破棄する必要がある
    cells_.clear();
    if (ren_) SDL_DestroyRenderer(ren_);
    if (win_) SDL_DestroyWindow(win_);
    SDL_Quit();
}

bool App::init() {
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO | SDL_INIT_EVENTS) != 0) {
        std::fprintf(stderr, "SDL_Init に失敗しました: %s\n", SDL_GetError());
        return false;
    }
    SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, "linear");
    SDL_SetYUVConversionMode(SDL_YUV_CONVERSION_AUTOMATIC);

    win_ = SDL_CreateWindow("Multi Player", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, 1280,
                            720, SDL_WINDOW_RESIZABLE);
    if (!win_) {
        std::fprintf(stderr, "ウインドウを作成できません: %s\n", SDL_GetError());
        return false;
    }
    ren_ = SDL_CreateRenderer(win_, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!ren_) ren_ = SDL_CreateRenderer(win_, -1, SDL_RENDERER_SOFTWARE);
    if (!ren_) {
        std::fprintf(stderr, "レンダラを作成できません: %s\n", SDL_GetError());
        return false;
    }
    SDL_SetRenderDrawBlendMode(ren_, SDL_BLENDMODE_BLEND);

    SDL_AudioSpec want{};
    want.freq = kAudioRate;
    want.format = AUDIO_F32SYS;
    want.channels = kAudioChannels;
    want.samples = 1024;
    want.callback = &App::audioCallback;
    want.userdata = this;
    SDL_AudioSpec have{};
    audio_ = SDL_OpenAudioDevice(nullptr, 0, &want, &have, 0);
    if (audio_) {
        SDL_PauseAudioDevice(audio_, 0);
    } else {
        // 音が出せなくても映像は壁時計で再生できるので起動は続ける
        std::fprintf(stderr, "音声デバイスを開けません（無音で再生します）: %s\n", SDL_GetError());
    }
    return true;
}

void App::audioCallback(void* userdata, Uint8* stream, int len) {
    auto* self = static_cast<App*>(userdata);
    float* out = reinterpret_cast<float*>(stream);
    int frames = len / int(sizeof(float) * kAudioChannels);
    std::fill(out, out + frames * kAudioChannels, 0.0f);
    // ミュート中も mixAudio は呼ぶ。音声を消費しないと音声時計が進まず、
    // デコードキューも詰まって映像まで止まってしまうため
    for (auto& c : self->cells_) c->player->mixAudio(out, frames);
    if (self->muteAll_) {
        std::fill(out, out + frames * kAudioChannels, 0.0f);
        return;
    }
    for (int i = 0; i < frames * kAudioChannels; ++i) out[i] = std::clamp(out[i], -1.0f, 1.0f);
}

void App::openFile(const std::string& path) {
    std::string err;
    auto player = Player::open(path, err, audio_ != 0);
    if (!player) {
        std::fprintf(stderr, "%s: %s\n", path.c_str(), err.c_str());
        std::string msg = path + "\n\n" + err;
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "読み込みエラー", msg.c_str(), win_);
        return;
    }
    auto cell = std::make_unique<Cell>();
    cell->player = std::move(player);
    // cells_ はオーディオスレッドからも走査されるので、変更時はデバイスをロックする
    if (audio_) SDL_LockAudioDevice(audio_);
    cells_.push_back(std::move(cell));
    if (audio_) SDL_UnlockAudioDevice(audio_);
    updateLayouts();
}

void App::closeCell(size_t index) {
    std::unique_ptr<Cell> removed;
    if (audio_) SDL_LockAudioDevice(audio_);
    removed = std::move(cells_[index]);
    cells_.erase(cells_.begin() + long(index));
    if (audio_) SDL_UnlockAudioDevice(audio_);
    updateLayouts();
    if (dragCell_ == removed.get()) endDrag();
    lastClickTarget_ = nullptr;
    // デコードスレッドの join はロック外で行う（removed のスコープ終了時）
}

void App::toggleFullscreen() { setFullscreen(!isFullscreen()); }

void App::setFullscreen(bool on) {
    // 切り替え直後はウインドウの大きさがまだ前のままなので、ここでは配置を計算しない。
    // サイズ変更の通知と次の描画で計算し直される
    SDL_SetWindowFullscreen(win_, on ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0);
}

bool App::isFullscreen() const { return (SDL_GetWindowFlags(win_) & SDL_WINDOW_FULLSCREEN) != 0; }

float App::toolbarHeight() const { return isFullscreen() ? 0.0f : kToolbarH; }

SDL_FRect App::muteButtonRect() const {
    float s = kToolbarH - 8.0f;
    return {8.0f, 4.0f, s * 1.4f, s};
}

void App::updateLayouts() {
    int winW = 0, winH = 0;
    SDL_GetRendererOutputSize(ren_, &winW, &winH);
    layouts_.clear();
    for (size_t i = 0; i < cells_.size(); ++i) layouts_.push_back(computeLayout(i, winW, winH));
}

CellLayout App::computeLayout(size_t index, int winW, int winH) const {
    float top = toolbarHeight();
    int n = int(cells_.size());
    int cols, rows;
    gridDims(n, cols, rows);
    float cw = float(winW) / cols, ch = (float(winH) - top) / rows;
    int col = int(index) % cols, row = int(index) / cols;
    SDL_FRect cell{col * cw, top + row * ch, cw, ch};
    if (n > 1) {
        cell.x += kCellGap;
        cell.y += kCellGap;
        cell.w -= kCellGap * 2;
        cell.h -= kCellGap * 2;
    }

    CellLayout l{};
    l.box = fitAspect(cell, kBoxAspect);
    l.video = fitAspect(l.box, cells_[index]->player->displayAspect());

    float bh = std::clamp(l.box.h * 0.09f, 26.0f, 44.0f);
    float pad = bh * 0.25f;
    l.bar = {l.box.x, l.box.y + l.box.h - bh, l.box.w, bh};
    l.play = {l.bar.x + pad * 0.5f, l.bar.y, bh, bh};
    l.seekKnob = bh * 0.2f;
    l.volKnob = bh * 0.15f;

    float cs = std::clamp(l.box.h * 0.07f, 22.0f, 36.0f);
    l.close = {l.box.x + l.box.w - cs - 6.0f, l.box.y + 6.0f, cs, cs};

    float volW = std::clamp(l.box.w * 0.15f, 50.0f, 110.0f);
    l.vol = {l.bar.x + l.bar.w - pad - volW, l.bar.y, volW, bh};
    float spk = bh * 0.7f;
    l.speaker = {l.vol.x - spk - pad * 0.5f, l.bar.y + (bh - spk) * 0.5f, spk, spk};

    l.textScale = std::max(1.0f, std::floor(bh / 16.0f));
    l.textX = l.play.x + l.play.w + pad * 0.5f;
    const Player& p = *cells_[index]->player;
    float tw = textWidth(timeLabel(p.duration(), p.duration()), l.textScale);
    float seekX = l.textX + tw + pad;
    l.showTime = (l.speaker.x - pad - seekX) >= 60.0f;
    if (!l.showTime) seekX = l.play.x + l.play.w + pad * 0.5f;
    l.seek = {seekX, l.bar.y, std::max(0.0f, l.speaker.x - pad - seekX), bh};
    return l;
}

int App::cellAt(float x, float y) const {
    for (size_t i = 0; i < layouts_.size(); ++i) {
        if (contains(layouts_[i].box, x, y)) return int(i);
    }
    return -1;
}

bool App::controlsVisible(const Cell& c, const CellLayout& l) const {
    if (drag_ != DragKind::None && dragCell_ == &c) return true;
    if (!contains(l.box, float(mouseX_), float(mouseY_))) return false;
    if (c.player->paused() || contains(l.bar, float(mouseX_), float(mouseY_))) return true;
    return SDL_GetTicks() - c.lastMove < kHideDelayMs;
}

void App::onMouseDown(const SDL_MouseButtonEvent& b) {
    if (b.button != SDL_BUTTON_LEFT) return;
    float x = float(b.x), y = float(b.y);
    int idx = y < toolbarHeight() ? -1 : cellAt(x, y);
    const void* target = y < toolbarHeight() ? static_cast<const void*>(&kToolbarArea)
                         : idx < 0            ? static_cast<const void*>(&kEmptyArea)
                                              : static_cast<const void*>(cells_[size_t(idx)].get());
    // 連続クリックの 2 回目以降は、1 回目と同じ対象の上でなければ無視する。
    // ×で閉じるとレイアウトが詰まり、2 回目が別の動画（の×）に当たってしまうため
    const void* prevTarget = lastClickTarget_;
    lastClickTarget_ = target;
    if (b.clicks >= 2 && prevTarget != target) {
        lastClickTarget_ = nullptr;
        return;
    }

    if (target == &kToolbarArea) {
        if (contains(muteButtonRect(), x, y)) muteAll_ = !muteAll_;
        return;
    }
    if (idx < 0) {
        if (b.clicks >= 2) toggleFullscreen();
        return;
    }
    Cell& c = *cells_[size_t(idx)];
    // closeCell で layouts_ が作り直されるので、参照ではなくコピーで持つ
    const CellLayout l = layouts_[size_t(idx)];
    bool vis = controlsVisible(c, l);
    c.lastMove = SDL_GetTicks();

    if (vis && contains(l.close, x, y)) {
        closeCell(size_t(idx));
        return;
    }
    if (vis && contains(l.bar, x, y)) {
        if (contains(l.play, x, y)) {
            c.player->togglePause();
        } else if (contains(l.seek, x, y) && c.player->duration() > 0) {
            drag_ = DragKind::Seek;
            dragCell_ = &c;
            dragPos_ = trackFraction(l.seek, l.seekKnob, x) * c.player->duration();
            c.player->seek(dragPos_);
            lastDragSeek_ = SDL_GetTicks();
        } else if (contains(l.vol, x, y)) {
            drag_ = DragKind::Volume;
            dragCell_ = &c;
            c.player->setVolume(float(trackFraction(l.vol, l.volKnob, x)));
        }
        return;
    }
    if (b.clicks >= 2) {
        // ダブルクリックの 1 回目で切り替わった再生状態を戻してから全画面を切り替える
        c.player->togglePause();
        toggleFullscreen();
    } else {
        c.player->togglePause();
    }
}

void App::updateDrag(int x) {
    if (drag_ == DragKind::None || !dragCell_) return;
    size_t idx = 0;
    while (idx < cells_.size() && cells_[idx].get() != dragCell_) ++idx;
    if (idx == cells_.size()) {
        endDrag();
        return;
    }
    const CellLayout& l = layouts_[idx];
    if (drag_ == DragKind::Seek) {
        dragPos_ = trackFraction(l.seek, l.seekKnob, float(x)) * dragCell_->player->duration();
        Uint32 now = SDL_GetTicks();
        // ドラッグ中に毎イベントでシークするとデコードが追いつかないので間引く
        if (now - lastDragSeek_ >= kDragSeekIntervalMs) {
            dragCell_->player->seek(dragPos_);
            lastDragSeek_ = now;
        }
    } else {
        dragCell_->player->setVolume(float(trackFraction(l.vol, l.volKnob, float(x))));
    }
}

void App::endDrag() {
    drag_ = DragKind::None;
    dragCell_ = nullptr;
}

void App::onMouseMotion(int x, int y) {
    mouseX_ = x;
    mouseY_ = y;
    int idx = cellAt(float(x), float(y));
    if (idx >= 0) cells_[size_t(idx)]->lastMove = SDL_GetTicks();
    updateDrag(x);
}

void App::handleEvent(const SDL_Event& e) {
    switch (e.type) {
        case SDL_QUIT:
            running_ = false;
            break;
        case SDL_DROPFILE:
            openFile(e.drop.file);
            SDL_free(e.drop.file);
            break;
        case SDL_MOUSEMOTION:
            onMouseMotion(e.motion.x, e.motion.y);
            break;
        case SDL_MOUSEBUTTONDOWN:
            onMouseDown(e.button);
            break;
        case SDL_MOUSEBUTTONUP:
            if (e.button.button == SDL_BUTTON_LEFT && drag_ != DragKind::None) {
                updateDrag(e.button.x);
                if (drag_ == DragKind::Seek && dragCell_) dragCell_->player->seek(dragPos_);
                endDrag();
            }
            break;
        case SDL_WINDOWEVENT:
            if (e.window.event == SDL_WINDOWEVENT_LEAVE) {
                mouseX_ = mouseY_ = -1;
            } else if (e.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) {
                updateLayouts();
            }
            break;
        case SDL_KEYDOWN: {
            SDL_Keycode k = e.key.keysym.sym;
            bool alt = (e.key.keysym.mod & KMOD_ALT) != 0;
            if (k == SDLK_F11 || (alt && (k == SDLK_RETURN || k == SDLK_KP_ENTER))) {
                toggleFullscreen();
            } else if (k == SDLK_ESCAPE && isFullscreen()) {
                setFullscreen(false);
            }
            break;
        }
        default:
            break;
    }
}

void App::uploadFrames() {
    for (auto& c : cells_) {
        c->player->update();
        FramePtr f = c->player->fetchVideoFrame();
        if (!f) continue;
        // GPU デコードの NV12 は変換せずそのまま渡し、CPU での並べ替えを省く
        bool nv12 = f->format == AV_PIX_FMT_NV12;
        Uint32 fmt = nv12 ? SDL_PIXELFORMAT_NV12 : SDL_PIXELFORMAT_IYUV;
        // 作成に失敗した条件では再試行しない（毎フレーム同じエラーを出さないため）
        if (c->texW != f->width || c->texH != f->height || c->texFmt != fmt) {
            if (c->tex) SDL_DestroyTexture(c->tex);
            c->tex = SDL_CreateTexture(ren_, fmt, SDL_TEXTUREACCESS_STREAMING, f->width,
                                       f->height);
            c->texW = f->width;
            c->texH = f->height;
            c->texFmt = fmt;
            if (!c->tex) std::fprintf(stderr, "テクスチャを作成できません: %s\n", SDL_GetError());
        }
        if (c->tex && nv12) {
            SDL_UpdateNVTexture(c->tex, nullptr, f->data[0], f->linesize[0], f->data[1],
                                f->linesize[1]);
        } else if (c->tex) {
            SDL_UpdateYUVTexture(c->tex, nullptr, f->data[0], f->linesize[0], f->data[1],
                                 f->linesize[1], f->data[2], f->linesize[2]);
        }
    }
}

void App::renderDropHint() {
    int w = 0, h = 0;
    SDL_GetRendererOutputSize(ren_, &w, &h);
    float top = toolbarHeight();
    float s = std::min(float(w), h - top) * 0.12f;
    float cx = w * 0.5f, cy = top + (h - top) * 0.5f;
    float lw = std::max(3.0f, s * 0.08f);
    // 下向き矢印とトレイで「ここにドロップ」を示す
    thickLine(ren_, cx, cy - s, cx, cy + s * 0.2f, lw, kHint);
    fillTriangle(ren_, {cx - s * 0.35f, cy}, {cx + s * 0.35f, cy}, {cx, cy + s * 0.45f}, kHint);
    float ty = cy + s * 0.75f;
    thickLine(ren_, cx - s, ty - s * 0.35f, cx - s, ty, lw, kHint);
    thickLine(ren_, cx - s - lw * 0.5f, ty, cx + s + lw * 0.5f, ty, lw, kHint);
    thickLine(ren_, cx + s, ty, cx + s, ty - s * 0.35f, lw, kHint);
}

void App::renderCell(Cell& c, const CellLayout& l) {
    fillRect(ren_, l.box, kBlack);
    if (c.tex) SDL_RenderCopyF(ren_, c.tex, nullptr, &l.video);
    if (!controlsVisible(c, l)) return;

    const Player& p = *c.player;
    float bh = l.bar.h;
    fillRect(ren_, l.bar, kBarBg);

    // 再生 / 一時停止ボタン
    float ix = l.play.x + bh * 0.3f, iy = l.play.y + bh * 0.28f, is = bh * 0.44f;
    if (p.paused()) {
        fillTriangle(ren_, {ix, iy}, {ix, iy + is}, {ix + is * 0.9f, iy + is * 0.5f}, kWhite);
    } else {
        fillRect(ren_, {ix, iy, is * 0.32f, is}, kWhite);
        fillRect(ren_, {ix + is * 0.6f, iy, is * 0.32f, is}, kWhite);
    }

    double dur = p.duration();
    double pos = (drag_ == DragKind::Seek && dragCell_ == &c) ? dragPos_ : p.position();

    if (l.showTime) {
        std::string label = timeLabel(pos, dur);
        drawText(ren_, l.textX, l.bar.y + (bh - 5 * l.textScale) * 0.5f, l.textScale, label,
                 kWhite);
    }

    float th = std::max(3.0f, bh * 0.1f);
    float frac = dur > 0 ? float(std::clamp(pos / dur, 0.0, 1.0)) : 0.0f;
    drawSlider(l.seek, l.seekKnob, th, frac, kAccent);
    drawSpeaker(l.speaker, p.volume() <= 0.0f || muteAll_);
    drawSlider(l.vol, l.volKnob, th, p.volume(), kWhite);

    // 閉じるボタン
    const SDL_FRect& cb = l.close;
    float r = cb.w * 0.5f, ccx = cb.x + r, ccy = cb.y + r;
    bool hot = contains(cb, float(mouseX_), float(mouseY_));
    fillCircle(ren_, ccx, ccy, r, hot ? SDL_Color{200, 40, 40, 230} : SDL_Color{0, 0, 0, 170});
    float d = r * 0.42f, cw = std::max(2.0f, r * 0.16f);
    thickLine(ren_, ccx - d, ccy - d, ccx + d, ccy + d, cw, kWhite);
    thickLine(ren_, ccx + d, ccy - d, ccx - d, ccy + d, cw, kWhite);
}

// area の高さの中央に、太さ thickness のトラックと、frac の位置のつまみを描く
void App::drawSlider(const SDL_FRect& area, float knob, float thickness, float frac,
                     SDL_Color fill) {
    float x = area.x + knob, w = area.w - knob * 2;
    if (w <= 0) return;
    float y = area.y + (area.h - thickness) * 0.5f;
    fillRect(ren_, {x, y, w, thickness}, kTrack);
    fillRect(ren_, {x, y, w * frac, thickness}, fill);
    fillCircle(ren_, x + w * frac, y + thickness * 0.5f, knob, kWhite);
}

void App::drawSpeaker(const SDL_FRect& sp, bool muted) {
    fillRect(ren_, {sp.x + sp.w * 0.1f, sp.y + sp.h * 0.35f, sp.w * 0.25f, sp.h * 0.3f}, kWhite);
    fillTriangle(ren_, {sp.x + sp.w * 0.2f, sp.y + sp.h * 0.5f},
                 {sp.x + sp.w * 0.6f, sp.y + sp.h * 0.15f},
                 {sp.x + sp.w * 0.6f, sp.y + sp.h * 0.85f}, kWhite);
    float lw = std::max(1.5f, sp.w * 0.08f);
    if (muted) {
        thickLine(ren_, sp.x + sp.w * 0.7f, sp.y + sp.h * 0.35f, sp.x + sp.w * 0.95f,
                  sp.y + sp.h * 0.65f, lw, kWhite);
        thickLine(ren_, sp.x + sp.w * 0.95f, sp.y + sp.h * 0.35f, sp.x + sp.w * 0.7f,
                  sp.y + sp.h * 0.65f, lw, kWhite);
    } else {
        thickLine(ren_, sp.x + sp.w * 0.75f, sp.y + sp.h * 0.35f, sp.x + sp.w * 0.75f,
                  sp.y + sp.h * 0.65f, lw, kWhite);
    }
}

void App::renderToolbar() {
    int w = 0, h = 0;
    SDL_GetRendererOutputSize(ren_, &w, &h);
    fillRect(ren_, {0.0f, 0.0f, float(w), kToolbarH}, kToolbarBg);

    SDL_FRect b = muteButtonRect();
    bool hot = contains(b, float(mouseX_), float(mouseY_));
    SDL_Color bg = muteAll_ ? SDL_Color{180, 50, 50, 255}
                            : (hot ? SDL_Color{80, 80, 80, 255} : SDL_Color{56, 56, 56, 255});
    if (muteAll_ && hot) bg = {210, 70, 70, 255};
    fillRect(ren_, b, bg);
    float s = b.h * 0.8f;
    drawSpeaker({b.x + (b.w - s) * 0.5f, b.y + (b.h - s) * 0.5f, s, s}, muteAll_);
}

void App::render() {
    SDL_SetRenderDrawColor(ren_, kBackground.r, kBackground.g, kBackground.b, kBackground.a);
    SDL_RenderClear(ren_);
    updateLayouts();
    if (!isFullscreen()) renderToolbar();
    if (cells_.empty()) {
        renderDropHint();
    } else {
        for (size_t i = 0; i < cells_.size(); ++i) renderCell(*cells_[i], layouts_[i]);
    }
    SDL_RenderPresent(ren_);
}

void App::run(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) openFile(argv[i]);

    while (running_) {
        Uint32 start = SDL_GetTicks();
        SDL_Event e;
        while (SDL_PollEvent(&e)) handleEvent(e);
        uploadFrames();
        render();
        // VSync が効かない環境や最小化中に CPU を使い切らないようにする
        Uint32 spent = SDL_GetTicks() - start;
        if (spent < 4) SDL_Delay(4 - spent);
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    App app;
    if (!app.init()) return 1;
    app.run(argc, argv);
    return 0;
}
