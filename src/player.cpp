#include "player.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

extern "C" {
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
}

namespace {

// 1080p で 1 本あたり約 18MB。9 本同時再生でもメモリを圧迫しない程度に抑える
constexpr size_t kMaxVideoFrames = 6;
constexpr double kMaxAudioSec = 1.0;
constexpr int64_t kMaxAudioFrames = int64_t(kMaxAudioSec * kAudioRate);
// 使い回す音声バッファの上限。キューに入る 1 秒分のチャンク数より十分多ければよい
constexpr size_t kMaxFreeAudioBufs = 64;
constexpr int kMaxDecodeErrorLogs = 10;
// 映像が壊れていて絵が出ない場合でも、音声はこの時間が過ぎたら鳴らし始める
constexpr auto kMaxWaitForVideo = std::chrono::seconds(1);

std::string avErr(int e) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(e, buf, sizeof(buf));
    return buf;
}

// YUVJ 系をそのまま swscale に渡すと非推奨の警告が毎回出るので、
// 同じ並びの通常フォーマットに読み替え、レンジは ensureSws で指定する
AVPixelFormat unJpegFormat(AVPixelFormat f) {
    switch (f) {
        case AV_PIX_FMT_YUVJ420P: return AV_PIX_FMT_YUV420P;
        case AV_PIX_FMT_YUVJ422P: return AV_PIX_FMT_YUV422P;
        case AV_PIX_FMT_YUVJ444P: return AV_PIX_FMT_YUV444P;
        case AV_PIX_FMT_YUVJ440P: return AV_PIX_FMT_YUV440P;
        case AV_PIX_FMT_YUVJ411P: return AV_PIX_FMT_YUV411P;
        default: return f;
    }
}

// 試す順に並べたハードウェアデコードの種類。vdpau は非推奨、vulkan は転送が遅いので使わない
constexpr AVHWDeviceType kHwTypes[] = {
    AV_HWDEVICE_TYPE_CUDA,  AV_HWDEVICE_TYPE_VAAPI,        AV_HWDEVICE_TYPE_D3D11VA,
    AV_HWDEVICE_TYPE_DXVA2, AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
};

bool hwDecodeDisabled() {
    const char* v = std::getenv("MULTI_PLAYER_HWDEC");
    return v && std::strcmp(v, "0") == 0;
}

// GPU デバイスの初期化は重くビデオメモリも使うので、全プレイヤーで 1 つを共有する。
// 失敗した種類も nullptr として覚え、開くたびに初期化を試さない。
// 再生中はずっと使うため、プロセス終了まで解放しない
AVBufferRef* sharedHwDevice(AVHWDeviceType type) {
    static std::mutex m;
    static std::map<AVHWDeviceType, AVBufferRef*> devices;
    std::lock_guard<std::mutex> lk(m);
    auto it = devices.find(type);
    if (it != devices.end()) return it->second;
    AVBufferRef* dev = nullptr;
    // 候補を順に試すので、ここでの失敗は表示しない（Intel/AMD 機で毎回 cuda の失敗が出て紛らわしいため）
    int r = av_hwdevice_ctx_create(&dev, type, nullptr, nullptr, 0);
    if (r < 0) {
        dev = nullptr;
    } else {
        std::fprintf(stderr, "ハードウェアデコード（%s）を使います\n",
                     av_hwdevice_get_type_name(type));
    }
    devices[type] = dev;
    return dev;
}

}  // namespace

std::unique_ptr<Player> Player::open(const std::string& path, std::string& err,
                                     bool enableAudio) {
    std::unique_ptr<Player> p(new Player());
    if (!p->init(path, err, enableAudio)) return nullptr;
    // オーディオスレッドで配列を伸ばしてメモリ確保が起きないよう、先に確保しておく
    p->freeAudioBufs_.reserve(kMaxFreeAudioBufs);
    p->waitVideoUntil_ = std::chrono::steady_clock::now() + kMaxWaitForVideo;
    p->thread_ = std::thread(&Player::run, p.get());
    return p;
}

Player::~Player() {
    {
        std::lock_guard<std::mutex> lk(m_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

CodecContextPtr Player::openCodec(int index, std::string& err, bool allowHw) {
    AVStream* st = fmt_->streams[index];
    const AVCodec* codec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!codec) {
        err = std::string("対応していないコーデックです: ") + avcodec_get_name(st->codecpar->codec_id);
        return nullptr;
    }
    CodecContextPtr ctx(avcodec_alloc_context3(codec));
    if (!ctx) {
        err = "デコーダの確保に失敗しました";
        return nullptr;
    }
    int r = avcodec_parameters_to_context(ctx.get(), st->codecpar);
    if (r >= 0) {
        ctx->thread_count = 0;
        ctx->pkt_timebase = st->time_base;
        if (allowHw && codec->type == AVMEDIA_TYPE_VIDEO) setupHwDecode(ctx.get(), codec);
        r = avcodec_open2(ctx.get(), codec, nullptr);
    }
    if (r < 0) {
        err = "デコーダを開けません: " + avErr(r);
        return nullptr;
    }
    return ctx;
}

void Player::setupHwDecode(AVCodecContext* ctx, const AVCodec* codec) {
    if (hwDecodeDisabled()) return;
    bool codecSupportsHw = false;
    for (AVHWDeviceType type : kHwTypes) {
        for (int i = 0;; ++i) {
            const AVCodecHWConfig* cfg = avcodec_get_hw_config(codec, i);
            if (!cfg) break;
            if (cfg->device_type != type || !(cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX)) {
                continue;
            }
            codecSupportsHw = true;
            AVBufferRef* dev = sharedHwDevice(type);
            if (!dev) break;
            ctx->hw_device_ctx = av_buffer_ref(dev);
            if (!ctx->hw_device_ctx) return;
            hwPixFmt_ = cfg->pix_fmt;
            ctx->opaque = this;
            ctx->get_format = &Player::selectFormat;
            // GPU デコードではフレームスレッドは速さに寄与せず、スレッドごとに
            // GPU 上の作業用画像が増えてビデオメモリを食うだけなので 1 本にする
            ctx->thread_count = 1;
            return;
        }
    }
    if (!codecSupportsHw) {
        std::fprintf(stderr, "この動画の形式（%s）は GPU デコードに対応していないため、CPU でデコードします\n",
                     codec->name);
        return;
    }
    static std::once_flag noDeviceLogged;
    std::call_once(noDeviceLogged, [] {
        std::fprintf(stderr, "GPU デコードを使えないため、CPU でデコードします\n");
    });
}

AVPixelFormat Player::selectFormat(AVCodecContext* ctx, const AVPixelFormat* fmts) {
    auto* self = static_cast<Player*>(ctx->opaque);
    for (const AVPixelFormat* p = fmts; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == self->hwPixFmt_) return *p;
    }
    // GPU が対応しないプロファイル（4:4:4 など）は CPU デコードに切り替える。
    // FFmpeg は GPU 側の初期化に失敗した場合も、その形式を除いてここを呼び直すので、表示は 1 回に限る
    if (!self->swFallback_) {
        std::fprintf(stderr, "この動画は GPU でデコードできないため、CPU でデコードします\n");
        self->swFallback_ = true;
    }
    for (const AVPixelFormat* p = fmts; *p != AV_PIX_FMT_NONE; ++p) {
        const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(*p);
        if (d && !(d->flags & AV_PIX_FMT_FLAG_HWACCEL)) return *p;
    }
    return AV_PIX_FMT_NONE;
}

bool Player::init(const std::string& path, std::string& err, bool enableAudio) {
    AVFormatContext* fmt = nullptr;
    int r = avformat_open_input(&fmt, path.c_str(), nullptr, nullptr);
    fmt_.reset(fmt);
    if (r < 0) {
        err = "ファイルを開けません: " + avErr(r);
        return false;
    }
    r = avformat_find_stream_info(fmt_.get(), nullptr);
    if (r < 0) {
        err = "ストリーム情報を取得できません: " + avErr(r);
        return false;
    }

    std::string vErr, aErr;
    int v = av_find_best_stream(fmt_.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    // 音楽ファイルのジャケット画像は動画として扱わない
    if (v >= 0 && !(fmt_->streams[v]->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
        vctx_ = openCodec(v, vErr);
        if (vctx_) vidx_ = v;
    }
    // 音声出力がないと音声キューが消費されずデコードが止まるため、音声ストリーム自体を開かない
    int a = av_find_best_stream(fmt_.get(), AVMEDIA_TYPE_AUDIO, -1, vidx_, nullptr, 0);
    if (a >= 0 && !enableAudio) {
        aErr = "音声デバイスを開けないため、音声は再生できません";
        a = -1;
    }
    if (a >= 0) actx_ = openCodec(a, aErr);
    if (actx_) {
        AVChannelLayout outLayout = AV_CHANNEL_LAYOUT_STEREO;
        AVChannelLayout inLayout;
        if (actx_->ch_layout.order == AV_CHANNEL_ORDER_UNSPEC) {
            av_channel_layout_default(&inLayout, actx_->ch_layout.nb_channels);
        } else {
            av_channel_layout_copy(&inLayout, &actx_->ch_layout);
        }
        SwrContext* swr = nullptr;
        r = swr_alloc_set_opts2(&swr, &outLayout, AV_SAMPLE_FMT_FLT, kAudioRate, &inLayout,
                                actx_->sample_fmt, actx_->sample_rate, 0, nullptr);
        swr_.reset(swr);
        av_channel_layout_uninit(&inLayout);
        if (r >= 0) r = swr_init(swr_.get());
        if (r >= 0) {
            aidx_ = a;
        } else {
            aErr = "音声変換の初期化に失敗しました: " + avErr(r);
            swr_.reset();
            actx_.reset();
        }
    }

    if (vidx_ < 0 && aidx_ < 0) {
        err = "再生できる映像・音声がありません";
        if (!vErr.empty()) err += "\n" + vErr;
        if (!aErr.empty()) err += "\n" + aErr;
        return false;
    }
    if (!vErr.empty()) std::fprintf(stderr, "[%s] 映像: %s\n", path.c_str(), vErr.c_str());
    if (!aErr.empty()) std::fprintf(stderr, "[%s] 音声: %s\n", path.c_str(), aErr.c_str());

    if (fmt_->start_time != AV_NOPTS_VALUE) startTime_ = fmt_->start_time / double(AV_TIME_BASE);
    if (fmt_->duration != AV_NOPTS_VALUE) duration_ = fmt_->duration / double(AV_TIME_BASE);

    if (vidx_ >= 0 && vctx_->width > 0 && vctx_->height > 0) {
        AVRational sar = av_guess_sample_aspect_ratio(fmt_.get(), fmt_->streams[vidx_], nullptr);
        double s = (sar.num > 0 && sar.den > 0) ? av_q2d(sar) : 1.0;
        aspect_ = vctx_->width * s / vctx_->height;
    }
    return true;
}

bool Player::queuesFullLocked() const {
    if (vidx_ >= 0 && vq_.size() >= kMaxVideoFrames) return true;
    if (aidx_ >= 0 && aqFrames_ >= kMaxAudioFrames) return true;
    return false;
}

void Player::clearQueuesLocked() {
    vq_.clear();
    for (auto& c : aq_) {
        if (freeAudioBufs_.size() >= kMaxFreeAudioBufs) break;
        freeAudioBufs_.push_back(std::move(c.samples));
    }
    aq_.clear();
    aqFrames_ = 0;
}

void Player::run() {
    PacketPtr pkt(av_packet_alloc());
    FramePtr frame(av_frame_alloc());
    if (!pkt || !frame) {
        std::fprintf(stderr, "メモリが足りないため、デコードを始められません\n");
        // 終端に達した扱いにして、メイン側で停止状態にさせる
        std::lock_guard<std::mutex> lk(m_);
        eof_ = true;
        return;
    }
    bool eof = false;

    while (true) {
        bool doSeek = false;
        double target = 0.0;
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return quit_ || seekReq_ || (!eof && !queuesFullLocked()); });
            if (quit_) break;
            if (seekReq_) {
                doSeek = true;
                target = seekTarget_;
                curSerial_ = serial_;
                seekReq_ = false;
                eof_ = false;
                clearQueuesLocked();
            }
        }

        if (doSeek) {
            performSeek(target);
            eof = false;
            continue;
        }

        int r = av_read_frame(fmt_.get(), pkt.get());
        if (r == AVERROR(EAGAIN)) continue;
        if (r < 0) {
            if (r != AVERROR_EOF) std::fprintf(stderr, "読み込みエラー: %s\n", avErr(r).c_str());
            // デコーダ内部に溜まっている最後のフレームを吐き出させる
            if (vctx_) decodePacket(vctx_.get(), nullptr, frame.get());
            if (actx_) decodePacket(actx_.get(), nullptr, frame.get());
            eof = true;
            std::lock_guard<std::mutex> lk(m_);
            eof_ = true;
            continue;
        }
        if (pkt->stream_index == vidx_) {
            decodePacket(vctx_.get(), pkt.get(), frame.get());
        } else if (pkt->stream_index == aidx_) {
            decodePacket(actx_.get(), pkt.get(), frame.get());
        }
        av_packet_unref(pkt.get());
        reopenAfterSwFallback();
    }
}

void Player::performSeek(double target) {
    lastTarget_ = target;
    int64_t ts = int64_t((target + startTime_) * AV_TIME_BASE);
    int r = av_seek_frame(fmt_.get(), -1, ts, AVSEEK_FLAG_BACKWARD);
    if (r < 0) std::fprintf(stderr, "シークに失敗しました: %s\n", avErr(r).c_str());
    if (vctx_) avcodec_flush_buffers(vctx_.get());
    if (actx_) avcodec_flush_buffers(actx_.get());
    if (swr_) {
        // 変換器内部に残ったシーク前のサンプルを捨てる
        swr_close(swr_.get());
        int sr = swr_init(swr_.get());
        if (sr < 0) {
            std::fprintf(stderr, "音声変換の再初期化に失敗しました（以降は無音）: %s\n",
                         avErr(sr).c_str());
        }
    }
    skipUntil_ = target;
    nextAudioPts_ = target;
    lastVideoPts_ = target;
    framesSinceSeek_ = 0;
}

// GPU 用に開いたデコーダは 1 スレッドなので、CPU に切り替わったらスレッド数を自動にして
// 開き直し、再生開始（またはシーク）位置からやり直す。切り替えは最初の映像より前に
// 起き、音声も最初の映像が出るまで鳴らさないので、やり直しても再生は乱れない。
// 映像を出した後に切り替わった場合は、参照フレームが失われて乱れるので開き直さない
void Player::reopenAfterSwFallback() {
    if (!swFallback_ || swReopened_) return;
    swReopened_ = true;
    if (framesSinceSeek_ != 0 || !reopenVideoForCpu()) return;
    std::lock_guard<std::mutex> lk(m_);
    if (!seekReq_) {
        seekReq_ = true;
        seekTarget_ = lastTarget_;
    }
}

bool Player::reopenVideoForCpu() {
    std::string err;
    CodecContextPtr ctx = openCodec(vidx_, err, false);
    if (!ctx) {
        std::fprintf(stderr, "CPU 用にデコーダを開き直せません（1 スレッドで続けます）: %s\n",
                     err.c_str());
        return false;
    }
    vctx_ = std::move(ctx);
    return true;
}

// 壊れたファイルではパケットごとに失敗し得るので、表示は先頭の数件に限る
void Player::logDecodeError(const char* what, int err) {
    if (decodeErrors_ >= kMaxDecodeErrorLogs) return;
    std::fprintf(stderr, "%s: %s\n", what, avErr(err).c_str());
    if (++decodeErrors_ == kMaxDecodeErrorLogs) {
        std::fprintf(stderr, "以降のデコードエラーは表示しません\n");
    }
}

void Player::decodePacket(AVCodecContext* ctx, const AVPacket* pkt, AVFrame* frame) {
    bool isVideo = ctx == vctx_.get();
    int r = avcodec_send_packet(ctx, pkt);
    // 壊れたパケット 1 つで再生全体を止めないよう、そのパケットだけ飛ばして続行する
    if (r < 0 && r != AVERROR_EOF && r != AVERROR(EAGAIN)) {
        logDecodeError(isVideo ? "映像のデコードに失敗したパケットを飛ばします"
                               : "音声のデコードに失敗したパケットを飛ばします",
                       r);
        return;
    }
    while (avcodec_receive_frame(ctx, frame) >= 0) {
        if (isVideo) {
            pushVideo(frame);
        } else {
            pushAudio(frame);
        }
        av_frame_unref(frame);
    }
}

double Player::videoPts(const AVFrame* frame) const {
    AVStream* st = fmt_->streams[vidx_];
    int64_t ts = frame->best_effort_timestamp;
    if (ts == AV_NOPTS_VALUE) ts = frame->pts;
    if (ts != AV_NOPTS_VALUE) return ts * av_q2d(st->time_base) - startTime_;
    AVRational fr = av_guess_frame_rate(fmt_.get(), st, nullptr);
    return lastVideoPts_ + (fr.num > 0 ? av_q2d(av_inv_q(fr)) : 1.0 / 30.0);
}

void Player::pushVideo(AVFrame* frame) {
    double pts = videoPts(frame);
    lastVideoPts_ = pts;
    if (pts < skipUntil_ - 0.001) return;

    FramePtr owned;
    if (frame->hw_frames_ctx) {
        owned = transferFromGpu(frame);
        if (!owned) return;
        frame = owned.get();
    }
    FramePtr out = toDisplayFormat(frame, std::move(owned));
    if (!out) return;

    ++framesSinceSeek_;
    std::lock_guard<std::mutex> lk(m_);
    vq_.push_back({std::move(out), pts, curSerial_});
}

// GPU 上の画像はメインメモリに転送してから扱う（8bit なら NV12 で届く）
FramePtr Player::transferFromGpu(const AVFrame* frame) {
    FramePtr sw(av_frame_alloc());
    if (!sw) return nullptr;
    int r = av_hwframe_transfer_data(sw.get(), frame, 0);
    if (r >= 0) r = av_frame_copy_props(sw.get(), frame);
    if (r < 0) {
        logDecodeError("GPU からの映像の転送に失敗しました", r);
        return nullptr;
    }
    return sw;
}

// 表示に使える形式（リミテッドレンジの YUV420P か NV12）にする。
// owned は frame を所有しているときに渡す。変換が要らなければコピーせずにそのまま返す
FramePtr Player::toDisplayFormat(AVFrame* frame, FramePtr owned) {
    // SDL の YUV テクスチャはリミテッドレンジ前提なので、フルレンジは変換して合わせる
    AVPixelFormat srcFmt = unJpegFormat(AVPixelFormat(frame->format));
    bool fullRange = srcFmt != frame->format || frame->color_range == AVCOL_RANGE_JPEG;
    bool direct = frame->format == AV_PIX_FMT_YUV420P || frame->format == AV_PIX_FMT_NV12;
    if (direct && !fullRange) return owned ? std::move(owned) : FramePtr(av_frame_clone(frame));

    FramePtr out(av_frame_alloc());
    if (!out) return nullptr;
    out->format = AV_PIX_FMT_YUV420P;
    out->width = frame->width;
    out->height = frame->height;
    if (av_frame_get_buffer(out.get(), 0) < 0 ||
        !ensureSws(frame->width, frame->height, srcFmt, fullRange)) {
        return nullptr;
    }
    sws_scale(sws_.get(), frame->data, frame->linesize, 0, frame->height, out->data,
              out->linesize);
    return out;
}

bool Player::ensureSws(int w, int h, AVPixelFormat srcFmt, bool fullRange) {
    // 初期化に失敗した条件でも記録しておき、同じ条件では再試行もログも繰り返さない
    if (swsW_ == w && swsH_ == h && swsFmt_ == srcFmt && swsFullRange_ == fullRange) {
        return sws_ != nullptr;
    }
    swsW_ = w;
    swsH_ = h;
    swsFmt_ = srcFmt;
    swsFullRange_ = fullRange;
    // 入出力が同じ形式・サイズだと swscale は単純コピーの経路を選び、後から
    // sws_setColorspaceDetails でレンジを変えても反映されない。初期化前にレンジを渡す
    sws_.reset(sws_alloc_context());
    if (!sws_) return false;
    SwsContext* s = sws_.get();
    av_opt_set_int(s, "srcw", w, 0);
    av_opt_set_int(s, "srch", h, 0);
    av_opt_set_int(s, "src_format", srcFmt, 0);
    av_opt_set_int(s, "dstw", w, 0);
    av_opt_set_int(s, "dsth", h, 0);
    av_opt_set_int(s, "dst_format", AV_PIX_FMT_YUV420P, 0);
    av_opt_set_int(s, "src_range", fullRange ? 1 : 0, 0);
    av_opt_set_int(s, "dst_range", 0, 0);
    av_opt_set_int(s, "sws_flags", SWS_BILINEAR, 0);
    int r = sws_init_context(s, nullptr, nullptr);
    if (r < 0) {
        std::fprintf(stderr, "映像の色変換を初期化できません: %s\n", avErr(r).c_str());
        sws_.reset();
        return false;
    }
    return true;
}

void Player::pushAudio(AVFrame* frame) {
    AVStream* st = fmt_->streams[aidx_];
    int64_t ts = frame->best_effort_timestamp;
    double pts = ts != AV_NOPTS_VALUE ? ts * av_q2d(st->time_base) - startTime_ : nextAudioPts_;

    int cap = swr_get_out_samples(swr_.get(), frame->nb_samples);
    if (cap <= 0) return;
    std::vector<float> buf;
    {
        std::lock_guard<std::mutex> lk(m_);
        if (!freeAudioBufs_.empty()) {
            buf = std::move(freeAudioBufs_.back());
            freeAudioBufs_.pop_back();
        }
    }
    buf.resize(size_t(cap) * kAudioChannels);
    uint8_t* outp = reinterpret_cast<uint8_t*>(buf.data());
    int n = swr_convert(swr_.get(), &outp, cap, const_cast<const uint8_t**>(frame->extended_data),
                        frame->nb_samples);
    double dur = n > 0 ? n / double(kAudioRate) : 0.0;
    if (n > 0) nextAudioPts_ = pts + dur;

    std::lock_guard<std::mutex> lk(m_);
    // 変換結果が空のときやシーク直後の読み飛ばしでは、取ったバッファを使い回し用に返す
    if (n <= 0 || pts + dur < skipUntil_) {
        if (freeAudioBufs_.size() < kMaxFreeAudioBufs) freeAudioBufs_.push_back(std::move(buf));
        return;
    }
    buf.resize(size_t(n) * kAudioChannels);
    aq_.push_back({std::move(buf), 0, pts, curSerial_});
    aqFrames_ += n;
}

void Player::setPausedInternal(bool p) {
    paused_ = p;
    clock_.setPaused(p);
}

void Player::togglePause() {
    if (ended_) {
        seek(0.0);
        setPausedInternal(false);
        return;
    }
    setPausedInternal(!paused_);
}

void Player::seek(double sec) {
    if (duration_ > 0) sec = std::clamp(sec, 0.0, duration_);
    if (sec < 0) sec = 0;
    {
        std::lock_guard<std::mutex> lk(m_);
        seekReq_ = true;
        seekTarget_ = sec;
        ++serial_;
        forceShow_ = true;
        waitVideoUntil_ = std::chrono::steady_clock::now() + kMaxWaitForVideo;
        eof_ = false;
        ended_ = false;
    }
    clock_.set(sec);
    cv_.notify_all();
}

double Player::position() const {
    if (ended_) return duration_;
    double p = std::max(0.0, clock_.get());
    if (duration_ > 0) p = std::min(p, duration_);
    return p;
}

void Player::setVolume(float v) { volume_ = std::clamp(v, 0.0f, 1.0f); }

FramePtr Player::fetchVideoFrame() {
    FramePtr result;
    {
        std::lock_guard<std::mutex> lk(m_);
        while (!vq_.empty() && vq_.front().serial != serial_) vq_.pop_front();
        if (forceShow_) {
            // シーク直後は一時停止中でも移動先の絵を出したいので、時計を待たずに表示する
            if (!vq_.empty()) {
                // 映像のみのファイルでは、開いてから最初の絵が出るまでの時間で時計が先に進み、
                // 冒頭のフレームが捨てられてしまう。表示した絵の位置に時計を合わせ直す。
                // 音声があれば音声出力側が時計を合わせるので、ここでは触らない
                if (aidx_ < 0) clock_.set(vq_.front().pts);
                result = std::move(vq_.front().frame);
                vq_.pop_front();
                forceShow_ = false;
            }
        } else {
            double now = clock_.get();
            while (!vq_.empty() && vq_.front().pts <= now) {
                result = std::move(vq_.front().frame);
                vq_.pop_front();
            }
        }
    }
    if (result) cv_.notify_all();
    return result;
}

void Player::update() {
    if (paused_ || ended_) return;
    bool done;
    {
        std::lock_guard<std::mutex> lk(m_);
        done = eof_ && !seekReq_ && vq_.empty() && aq_.empty();
    }
    if (done) {
        ended_ = true;
        setPausedInternal(true);
    }
}

void Player::mixAudio(float* out, int frames) {
    if (paused_ || aidx_ < 0) return;
    float vol = volume_;
    bool consumed = false;
    {
        std::lock_guard<std::mutex> lk(m_);
        // GPU デコードは最初の 1 枚が出るまでに時間がかかる。その間に音声を進めると
        // 時計が先行し、冒頭の映像が遅れ扱いで捨てられるので、最初の絵が出るまで待つ
        // 映像が先に終わる動画で映像のない区間にいる場合は、音声だけがすぐ満杯まで溜まるので、
        // そこで待つのをやめる（通常の動画では最初の映像より先に満杯になることはない）
        if (vidx_ >= 0 && forceShow_ && !eof_ && aqFrames_ < kMaxAudioFrames &&
            std::chrono::steady_clock::now() < waitVideoUntil_) {
            return;
        }
        bool clockSet = false;
        int need = frames;
        float* dst = out;
        while (need > 0 && !aq_.empty()) {
            AudioChunk& c = aq_.front();
            size_t avail = (c.samples.size() - c.offset) / kAudioChannels;
            if (c.serial == serial_) {
                if (!clockSet) {
                    clock_.set(c.pts + double(c.offset / kAudioChannels) / kAudioRate);
                    clockSet = true;
                }
                size_t n = std::min<size_t>(size_t(need), avail);
                const float* src = c.samples.data() + c.offset;
                for (size_t i = 0; i < n * kAudioChannels; ++i) dst[i] += src[i] * vol;
                dst += n * kAudioChannels;
                need -= int(n);
                c.offset += n * kAudioChannels;
                aqFrames_ -= int64_t(n);
                consumed = true;
                if (c.offset < c.samples.size()) continue;
            } else {
                aqFrames_ -= int64_t(avail);
            }
            if (freeAudioBufs_.size() < kMaxFreeAudioBufs) {
                freeAudioBufs_.push_back(std::move(c.samples));
            }
            aq_.pop_front();
        }
    }
    if (consumed) cv_.notify_all();
}
