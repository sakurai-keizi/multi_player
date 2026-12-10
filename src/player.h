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
    /// 返り値は YUV420P か NV12（ハードウェアデコード時）の AVFrame で、
    /// 呼び出し側が av_frame_free する。無ければ nullptr。
    AVFrame* fetchVideoFrame();
    /// 末尾到達の判定など、毎フレーム呼ぶ状態更新（メインスレッド用）。
    void update();
    /// out に frames サンプル分の音声を加算合成する（オーディオスレッド用）。
    void mixAudio(float* out, int frames);

private:
    struct VideoFrame {
        AVFrame* frame;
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
    bool openCodec(int index, AVCodecContext** out, std::string& err, bool allowHw = true);
    bool reopenVideoForCpu();
    void setupHwDecode(AVCodecContext* ctx, const AVCodec* codec);
    static AVPixelFormat selectFormat(AVCodecContext* ctx, const AVPixelFormat* fmts);
    void run();
    void decodePacket(AVCodecContext* ctx, const AVPacket* pkt, AVFrame* frame, int serial,
                      double skipUntil);
    void pushVideo(AVFrame* frame, int serial, double skipUntil);
    void pushAudio(AVFrame* frame, int serial, double skipUntil);
    bool ensureSws(int w, int h, AVPixelFormat srcFmt, bool fullRange);
    bool queuesFullLocked() const;
    void clearQueuesLocked();
    void setPausedInternal(bool p);

    AVFormatContext* fmt_ = nullptr;
    AVCodecContext* vctx_ = nullptr;
    AVCodecContext* actx_ = nullptr;
    int vidx_ = -1;
    int aidx_ = -1;
    SwrContext* swr_ = nullptr;
    SwsContext* sws_ = nullptr;
    int swsW_ = 0;
    int swsH_ = 0;
    AVPixelFormat swsFmt_ = AV_PIX_FMT_NONE;
    bool swsFullRange_ = false;
    // ハードウェアデコードで使うピクセル形式（使わないなら AV_PIX_FMT_NONE）
    AVPixelFormat hwPixFmt_ = AV_PIX_FMT_NONE;
    // GPU が対応しない形式だと分かり、CPU デコードに切り替わった（デコードスレッド専用）
    bool swFallback_ = false;
    bool swReopened_ = false;
    int framesSinceSeek_ = 0;
    double startTime_ = 0.0;
    double duration_ = 0.0;
    double aspect_ = 16.0 / 9.0;
    // デコードスレッド専用
    double lastVideoPts_ = 0.0;
    double nextAudioPts_ = 0.0;
    int decodeErrors_ = 0;

    std::thread thread_;
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::deque<VideoFrame> vq_;
    std::deque<AudioChunk> aq_;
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

    std::atomic<bool> paused_{false};
    std::atomic<float> volume_{1.0f};
    bool ended_ = false;
    Clock clock_;
};
