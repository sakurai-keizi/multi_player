#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

// 全プレイヤー共通のミキサー出力形式（float32 インターリーブ）
constexpr int kAudioRate = 48000;
constexpr int kAudioChannels = 2;

// FFmpeg のオブジェクトを unique_ptr で持つための解放関数
struct AVFrameDeleter {
    void operator()(AVFrame* p) const { av_frame_free(&p); }
};
struct AVPacketDeleter {
    void operator()(AVPacket* p) const { av_packet_free(&p); }
};
struct AVCodecContextDeleter {
    void operator()(AVCodecContext* p) const { avcodec_free_context(&p); }
};
struct AVFormatContextDeleter {
    void operator()(AVFormatContext* p) const { avformat_close_input(&p); }
};
struct SwrContextDeleter {
    void operator()(SwrContext* p) const { swr_free(&p); }
};
struct SwsContextDeleter {
    void operator()(SwsContext* p) const { sws_freeContext(p); }
};
using FramePtr = std::unique_ptr<AVFrame, AVFrameDeleter>;
using PacketPtr = std::unique_ptr<AVPacket, AVPacketDeleter>;
using CodecContextPtr = std::unique_ptr<AVCodecContext, AVCodecContextDeleter>;
using FormatContextPtr = std::unique_ptr<AVFormatContext, AVFormatContextDeleter>;
using SwrContextPtr = std::unique_ptr<SwrContext, SwrContextDeleter>;
using SwsContextPtr = std::unique_ptr<SwsContext, SwsContextDeleter>;

// 再生位置の基準時計。音声があれば音声出力側が随時 set() で補正する。
class Clock {
public:
    double get() const {
        std::lock_guard<std::mutex> lk(m_);
        return paused_ ? base_ : base_ + elapsed();
    }
    void set(double pts) {
        std::lock_guard<std::mutex> lk(m_);
        base_ = pts;
        t0_ = std::chrono::steady_clock::now();
    }
    void setPaused(bool p) {
        std::lock_guard<std::mutex> lk(m_);
        if (p == paused_) return;
        if (p) base_ += elapsed();
        t0_ = std::chrono::steady_clock::now();
        paused_ = p;
    }

private:
    double elapsed() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    }
    mutable std::mutex m_;
    double base_ = 0.0;
    std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now();
    bool paused_ = false;
};

// 1本の動画ファイルのデコードと再生状態を管理する。
// デコードは専用スレッドで行い、映像フレームはメインスレッド、音声はオーディオスレッドが取り出す。
class Player {
public:
    /// ファイルを開いてデコードを開始する。失敗時は nullptr を返し err に理由を入れる。
    /// enableAudio が false なら音声ストリームは開かず、映像だけ再生する。
    static std::unique_ptr<Player> open(const std::string& path, std::string& err,
                                        bool enableAudio);
    ~Player();

    Player(const Player&) = delete;
    Player& operator=(const Player&) = delete;

    /// 一時停止と再開を切り替える。末尾まで再生済みなら先頭から再生し直す。
    void togglePause();
    /// 一時停止中かどうか。
    bool paused() const { return paused_; }
    /// 指定秒へシークする。
    void seek(double sec);
    /// 現在の再生位置（秒）。
    double position() const;
    /// 動画の長さ（秒）。不明なら 0。
    double duration() const { return duration_; }
    /// 音量を 0.0〜1.0 で設定する。
    void setVolume(float v);
    /// 現在の音量。
    float volume() const { return volume_; }
    /// 表示アスペクト比（幅/高さ）。映像がない場合は 16:9。
    double displayAspect() const { return aspect_; }

    /// 今表示すべき映像フレームを取り出す（メインスレッド用）。
    /// 返り値は YUV420P か NV12（ハードウェアデコード時）の AVFrame。無ければ空。
    FramePtr fetchVideoFrame();
    /// 末尾到達の判定など、毎フレーム呼ぶ状態更新（メインスレッド用）。
    void update();
    /// out に frames サンプル分の音声を加算合成する（オーディオスレッド用）。
    void mixAudio(float* out, int frames);

private:
    struct VideoFrame {
        FramePtr frame;
        double pts;
        int serial;
    };
    struct AudioChunk {
        std::vector<float> samples;
        size_t offset;
        double pts;
        int serial;
    };

    Player() = default;
    bool init(const std::string& path, std::string& err, bool enableAudio);
    CodecContextPtr openCodec(int index, std::string& err, bool allowHw = true);
    void setupHwDecode(AVCodecContext* ctx, const AVCodec* codec);
    static AVPixelFormat selectFormat(AVCodecContext* ctx, const AVPixelFormat* fmts);

    // デコードスレッドで動く処理
    void run();
    void performSeek(double target);
    void reopenAfterSwFallback();
    bool reopenVideoForCpu();
    void decodePacket(AVCodecContext* ctx, const AVPacket* pkt, AVFrame* frame);
    void pushVideo(AVFrame* frame);
    void pushAudio(AVFrame* frame);
    double videoPts(const AVFrame* frame) const;
    FramePtr transferFromGpu(const AVFrame* frame);
    FramePtr toDisplayFormat(AVFrame* frame, FramePtr owned);
    bool ensureSws(int w, int h, AVPixelFormat srcFmt, bool fullRange);
    void logDecodeError(const char* what, int err);

    bool queuesFullLocked() const;
    void clearQueuesLocked();
    void setPausedInternal(bool p);

    // --- 開いた後は変わらない（どのスレッドからも読むだけ） ---
    FormatContextPtr fmt_;
    int vidx_ = -1;
    int aidx_ = -1;
    double startTime_ = 0.0;
    double duration_ = 0.0;
    double aspect_ = 16.0 / 9.0;
    // ハードウェアデコードで使うピクセル形式（使わないなら AV_PIX_FMT_NONE）
    AVPixelFormat hwPixFmt_ = AV_PIX_FMT_NONE;

    // --- デコードスレッド専用 ---
    CodecContextPtr vctx_;
    CodecContextPtr actx_;
    SwrContextPtr swr_;
    SwsContextPtr sws_;
    int swsW_ = 0;
    int swsH_ = 0;
    AVPixelFormat swsFmt_ = AV_PIX_FMT_NONE;
    bool swsFullRange_ = false;
    int curSerial_ = 0;
    double skipUntil_ = -1e18;
    double lastTarget_ = 0.0;
    double lastVideoPts_ = 0.0;
    double nextAudioPts_ = 0.0;
    int decodeErrors_ = 0;
    int framesSinceSeek_ = 0;
    // GPU が対応しない形式だと分かり、CPU デコードに切り替わった
    bool swFallback_ = false;
    bool swReopened_ = false;

    // --- m_ で守る（デコード・メイン・オーディオの各スレッドで共有） ---
    std::thread thread_;
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::deque<VideoFrame> vq_;
    std::deque<AudioChunk> aq_;
    // 再生し終えた音声バッファ。オーディオスレッドでメモリを解放せず、デコード側で使い回す
    std::vector<std::vector<float>> freeAudioBufs_;
    int64_t aqFrames_ = 0;
    bool seekReq_ = false;
    double seekTarget_ = 0.0;
    // シークのたびに増やし、シーク前にデコードされた古いデータを識別して捨てる
    int serial_ = 0;
    bool forceShow_ = true;
    // 再生開始・シーク直後に、最初の映像が出るまで音声を待たせる期限
    std::chrono::steady_clock::time_point waitVideoUntil_;
    bool eof_ = false;
    bool quit_ = false;

    // --- メインスレッドが書き、他のスレッドも読む ---
    std::atomic<bool> paused_{false};
    std::atomic<float> volume_{1.0f};
    // メインスレッド専用
    bool ended_ = false;
    Clock clock_;
};
